"""Tests for the X299 fp32/fp64 period-2 control.

The synthetic tests pin the metric definitions and the predeclared decision rule; the
operator tests pin the measured clamp (a regression guard: if the clamp disappears or moves,
these tests fail); the evidence tests re-run the fail-closed ``--check`` on a copy of the
committed evidence and prove that a mutated arm is rejected.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / ".." / ".." / "src"))

import x299_fp64_period2_control as X  # noqa: E402

DOCS = HERE / ".." / ".." / "docs" / "suboff_accuracy"
ARMS = [
    DOCS / "X299_arm_A_L20_fp32.json",
    DOCS / "X299_arm_B_L20_fp64.json",
    DOCS / "X299_arm_C_L20_fp64_sponge.json",
    DOCS / "X299_arm_D_L20_fp32_sponge.json",
]
LINK = [DOCS / "X299_arm_E_L30_fp32.json"]
PROBE = DOCS / "X299_probe.json"
EVIDENCE = DOCS / "X299_fp64_period2_control.json"

U_LU = 0.1 / math.sqrt(3.0)


# --------------------------------------------------------------------------- metrics
def _alternating(n: int, rate: float, amp: float = 1.0e-3, mean: float = 4.0e-2) -> list[float]:
    t = np.arange(n, dtype=np.float64)
    return [float(mean + amp * math.exp(rate * k) * (1.0 if k % 2 == 0 else -1.0)) for k in t]


def test_envelope_growth_recovers_known_rate():
    series = _alternating(600, 0.02)
    out = X.envelope_growth(series)
    assert out["detected"] is True
    assert out["best"] is not None
    assert out["rate_per_step"] == pytest.approx(0.02, rel=0.05)


def test_envelope_growth_recovers_decay():
    series = _alternating(600, -0.01)
    out = X.envelope_growth(series)
    assert out["detected"] is True
    assert out["rate_per_step"] == pytest.approx(-0.01, abs=2.0e-3)


def test_envelope_growth_constant_series_not_detected():
    out = X.envelope_growth([4.0e-2] * 600)
    assert out["detected"] is False
    assert out["rate_per_step"] is None


def test_envelope_growth_drift_without_alternation_not_detected():
    series = [4.0e-2 + 1.0e-5 * k for k in range(600)]
    out = X.envelope_growth(series)
    assert out["detected"] is False


def test_envelope_growth_needs_enough_blocks():
    series = _alternating(80, 0.02)  # four 20-step blocks, fewer than the six required
    out = X.envelope_growth(series)
    assert out["n_blocks"] == 4
    assert out["detected"] is False


def test_envelope_growth_reports_a_non_finite_series():
    series = _alternating(600, 0.02)
    series[400] = float("nan")
    out = X.envelope_growth(series)
    assert out["detected"] is False
    assert out["rate_per_step"] is None
    assert out["envelope_error"] == "non-finite or empty series"


def test_tail_growth_reports_a_non_finite_series():
    series = _alternating(600, 0.02)
    series[10] = float("nan")
    out = X.tail_growth(series)
    assert out["rate_per_step"] is None


def test_tail_growth_uses_the_last_blocks():
    series = _alternating(600, 0.05)
    out = X.tail_growth(series, block=20, n_blocks=3)
    assert out["n_blocks"] == 3
    assert out["rate_per_step"] == pytest.approx(0.05, rel=0.1)


def test_last_window_growth_is_secondary_only():
    series = _alternating(600, 0.02)
    out = X.last_window_growth(series)
    assert out["window_first_step"] == 360
    assert out["rate_per_step"] is not None


# --------------------------------------------------------------------------- decision
@pytest.mark.parametrize(
    "g32,g64,det32,det64,verdict",
    [
        (0.02, 0.02, True, True, "PREDICTION_CONFIRMED"),
        (0.02, 0.06, True, True, "PREDICTION_CONFIRMED"),
        (0.02, 0.006, True, True, "PREDICTION_CONFIRMED"),
        (0.02, 0.002, True, True, "PREDICTION_FALSIFIED"),
        (0.02, 0.004, True, True, "INCONCLUSIVE"),
        (0.02, 0.2, True, True, "INCONCLUSIVE"),
        (0.02, -0.005, True, True, "PREDICTION_FALSIFIED"),
        (0.02, None, True, False, "PREDICTION_FALSIFIED"),
        (None, 0.02, False, True, "NON_INFORMATIVE"),
        (0.0, 0.02, True, True, "NON_INFORMATIVE"),
    ],
)
def test_decide_bands(g32, g64, det32, det64, verdict):
    out = X.decide(g32, g64, det32, det64)
    assert out["verdict"] == verdict


def test_decide_reports_the_raw_ratio():
    out = X.decide(0.02, -0.005, True, True)
    assert out["R"] == pytest.approx(-0.25)


# ------------------------------------------------------------------- comparability
def _fake_arm(name: str, dtype: str, L: float = 20.0, steps: int = 600, sponge: bool = False):
    observed = f"old:torch.{'float64' if dtype == 'fp64' else 'float32'}"
    return {
        "arm": {
            "name": name,
            "dtype": dtype,
            "L": L,
            "re": 5.0e5,
            "ma": 0.1,
            "steps": steps,
            "kernel": "bgk_smag",
            "ramp_steps": 300,
            "wall_mode": "wall_model_slip",
            "solid_handling": "marine_bounce",
            "geometry": "suboff",
            "inlet_sponge": sponge,
        },
        "dtype_evidence": {"population_dtypes_observed": [observed]},
        "series_finite": {"ct_cv": True, "ke_roi": True, "ct_me": True},
    }


def test_comparability_accepts_a_clean_pair():
    arms = [_fake_arm("a", "fp32"), _fake_arm("b", "fp64")]
    assert X.comparability(arms)["ok"] is True


def test_comparability_rejects_grid_mismatch():
    arms = [_fake_arm("a", "fp32"), _fake_arm("b", "fp64", L=30.0)]
    out = X.comparability(arms)
    assert out["ok"] is False
    assert any("L=" in p for p in out["problems"])


def test_comparability_rejects_single_precision():
    arms = [_fake_arm("a", "fp32"), _fake_arm("b", "fp32")]
    out = X.comparability(arms)
    assert out["ok"] is False
    assert any("two precisions" in p for p in out["problems"])


def test_comparability_rejects_wrong_dtype_evidence():
    arm = _fake_arm("b", "fp64")
    arm["dtype_evidence"]["population_dtypes_observed"] = ["old:torch.float32"]
    out = X.comparability([_fake_arm("a", "fp32"), arm])
    assert out["ok"] is False
    assert any("not observed" in p for p in out["problems"])


def test_comparability_rejects_non_finite_series():
    arm = _fake_arm("b", "fp64")
    arm["series_finite"]["ct_cv"] = False
    out = X.comparability([_fake_arm("a", "fp32"), arm])
    assert out["ok"] is False
    assert any("non-finite" in p for p in out["problems"])


# --------------------------------------------------------------------------- operator
def test_stress_mode_invariants():
    from tensorlbm.d3q19 import C

    c = np.asarray(C, dtype=np.float64)
    h = X._stress_mode()
    assert h.shape == (19,)
    assert float(h.sum()) == pytest.approx(0.0, abs=1e-12)
    assert [float(v) for v in (c.T @ h)] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert float(c[:, 0] * c[:, 1] @ h) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("delta", [1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3])
def test_pure_bgk_recovers_the_nominal_delta(delta):
    row = X.tau_eff_single_step(0.5 + delta, "fp64", 3.0e-3, 0.0, U_LU, "pure_bgk")
    assert row["delta_eff_over_delta"] == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("delta", [1.0e-6, 3.0e-6, 1.0e-5, 3.0e-5])
def test_runner_operator_clamps_tau_eff(delta):
    """Regression guard: the runner's kernel cannot go below delta_eff = 1e-4."""
    row64 = X.tau_eff_single_step(0.5 + delta, "fp64", 3.0e-3, 0.0, U_LU, "smagorinsky_bgk")
    assert row64["delta_eff"] == pytest.approx(1.0e-4, rel=1e-6)
    assert row64["delta_eff_over_delta"] > 1.0
    # fp32 rounds the clamp to 1.0029e-4 (the X17 parameter-rounding effect, ~0.3 %)
    row32 = X.tau_eff_single_step(0.5 + delta, "fp32", 3.0e-3, 0.0, U_LU, "smagorinsky_bgk")
    assert row32["delta_eff"] == pytest.approx(1.0e-4, rel=5e-3)


def test_runner_operator_is_unclamped_above_the_floor():
    row = X.tau_eff_single_step(0.5 + 3.0e-4, "fp64", 3.0e-3, 0.0, U_LU, "smagorinsky_bgk")
    assert row["delta_eff_over_delta"] == pytest.approx(1.0, rel=1e-6)


def test_gemm_fast_path_has_no_clamp():
    row = X.tau_eff_single_step(0.5 + 1.0e-6, "fp64", 3.0e-3, 0.0, U_LU, "gemm")
    assert row["delta_eff_over_delta"] == pytest.approx(1.0, rel=1e-6)


def test_smagorinsky_adds_viscosity_above_the_clamp():
    plain = X.tau_eff_single_step(0.5 + 1.0e-4, "fp64", 3.0e-3, 0.0, U_LU, "smagorinsky_bgk")
    les = X.tau_eff_single_step(0.5 + 1.0e-4, "fp64", 3.0e-3, 0.05, U_LU, "smagorinsky_bgk")
    assert les["delta_eff"] > plain["delta_eff"]


# --------------------------------------------------------------------------- evidence
def _evidence_available() -> bool:
    return EVIDENCE.exists() and PROBE.exists() and all(p.exists() for p in ARMS + LINK)


def _copy_evidence(tmp: Path) -> tuple[Path, list[str], list[str], str]:
    for src in ARMS + LINK + [PROBE, EVIDENCE]:
        shutil.copy(src, tmp / src.name)
    arms = [str(tmp / p.name) for p in ARMS]
    link = [str(tmp / p.name) for p in LINK]
    return tmp / EVIDENCE.name, arms, link, str(tmp / PROBE.name)


@pytest.mark.skipif(not _evidence_available(), reason="committed evidence not present")
def test_check_reproduces_the_committed_evidence(tmp_path):
    evidence, arms, link, probe = _copy_evidence(tmp_path)
    assert X.check(str(evidence), arms, probe, link) == 0


@pytest.mark.skipif(not _evidence_available(), reason="committed evidence not present")
def test_check_fails_closed_on_a_mutated_arm(tmp_path):
    evidence, arms, link, probe = _copy_evidence(tmp_path)
    data = json.loads(Path(arms[0]).read_text(encoding="utf-8"))
    data["x299"]["primary"]["rate_per_step"] = 0.5
    Path(arms[0]).write_text(json.dumps(data), encoding="utf-8")
    assert X.check(str(evidence), arms, probe, link) == 1


@pytest.mark.skipif(not _evidence_available(), reason="committed evidence not present")
def test_check_fails_closed_on_a_mutated_decision(tmp_path):
    evidence, arms, link, probe = _copy_evidence(tmp_path)
    stored = json.loads(Path(evidence).read_text(encoding="utf-8"))
    stored["decision"]["verdict"] = "PREDICTION_CONFIRMED"
    Path(evidence).write_text(json.dumps(stored), encoding="utf-8")
    assert X.check(str(evidence), arms, probe, link) == 1


@pytest.mark.skipif(not _evidence_available(), reason="committed evidence not present")
def test_committed_verdict_is_the_falsified_branch():
    stored = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert stored["decision"]["verdict"] == "PREDICTION_FALSIFIED"
    assert stored["decision"]["R"] is None or stored["decision"]["R"] <= X.RATIO_FALSIFIED
    assert stored["comparability"]["ok"] is True
    assert stored["control_valid"] is True


@pytest.mark.skipif(not _evidence_available(), reason="committed evidence not present")
def test_arm_dtype_evidence_matches_the_request():
    for path in ARMS + LINK:
        data = json.loads(path.read_text(encoding="utf-8"))
        want = "float64" if data["x299"]["arm"]["dtype"] == "fp64" else "float32"
        observed = data["x299"]["dtype_evidence"]["population_dtypes_observed"]
        assert observed, f"{path.name}: no dtype evidence"
        assert all(entry.endswith(want) for entry in observed), (path.name, observed)


@pytest.mark.skipif(not _evidence_available(), reason="committed evidence not present")
def test_probe_records_the_clamp_and_the_fp32_stall():
    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    gate = probe["gate"]
    assert gate["measured_clamp_floor_delta"] == pytest.approx(1.0e-4, rel=1e-3)
    assert gate["predeclared_control_valid"] is False
    assert gate["fp64_control_valid"] is True
    assert gate["fp32_stall_detected"] is True
    assert gate["fp32_stall_largest_amplitude"] == pytest.approx(3.0e-5)
