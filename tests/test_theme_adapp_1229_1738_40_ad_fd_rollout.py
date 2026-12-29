"""Contract tests for the multi-step AD/FD cross-validation harness.

The tests lock the predeclared gates (FP64 accuracy, FP32 adjoint accuracy, the
finite-difference floor criterion and the injected-defect detection power), the
independent re-derivation from the raw rows (fail-closed against tampering and
against relaxed tolerances) and the invalid-input behaviour.
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.theme_adapp_1229_1738_40_ad_fd_rollout import (  # noqa: E402
    AD32_RTOL,
    FD32_LEGACY_RTOL,
    FLOOR_KAPPA,
    FP32_STEPS,
    FP64_RTOL,
    FP64_STEPS,
    INJECTED_DEFECTS,
    REQUIRED_CATCH,
    REQUIRED_MISS,
    SCENARIOS,
    SCHEMA,
    Scenario,
    _ad_directional,
    _fd_row,
    _quadratic_toy,
    assemble,
    markdown_tables,
    measure,
    run_harness,
    verify,
)

_TOOL = _ROOT / "tools" / "theme_adapp_1229_1738_40_ad_fd_rollout.py"
_EVIDENCE = _ROOT / "docs" / "theme_adapp_1229_1738_40" / "results.json"


@pytest.fixture(scope="module")
def result() -> dict:
    return run_harness()


@pytest.fixture(scope="module")
def gated(result: dict) -> list[dict]:
    return [d for d in result["directions"] if not d["informational"]]


# --------------------------------------------------------------------------
# coverage and gates
# --------------------------------------------------------------------------


def test_schema_and_direction_coverage(result: dict, gated: list[dict]) -> None:
    assert result["schema"] == SCHEMA
    assert [d["name"] for d in result["directions"]] == [s.name for s in SCENARIOS]
    assert len(gated) >= 8
    assert result["summary"]["gated_directions"] == len(gated)
    assert result["summary"]["directions"] == len(SCENARIOS)
    for d, scenario in zip(result["directions"], SCENARIOS):
        assert d["param"] == scenario.param
        assert d["kind"] == scenario.kind
        assert d["steps"] == scenario.steps
        assert d["shape"] == list(scenario.shape)
        assert d["informational"] is scenario.informational
        assert len(d["fp64_rows"]) == len(FP64_STEPS)
        assert len(d["fp32_rows"]) == len(FP32_STEPS)
        assert len(d["floor_points"]) == len(FP32_STEPS)
        assert len(d["noise_samples"]) == 5
        assert [row["delta"] for row in d["injected"]] == list(INJECTED_DEFECTS)
    names = {d["name"] for d in gated}
    # multi-step rollouts, boundary closures and soft solids are all present
    assert {"periodic_tau", "periodic_state"} <= names
    assert {"inlet_ux", "outlet_u_conv"} <= names
    assert {"sphere_radius", "suboff_r_over_l"} <= names


def test_fp64_gate_all_gated_directions(result: dict, gated: list[dict]) -> None:
    assert result["summary"]["fp64_gate_pass"] == len(gated)
    assert result["summary"]["fp64_best_max_rel"] <= FP64_RTOL
    for d in gated:
        assert d["fp64_gate_pass"] is True
        assert d["fp64_best_rel"] <= FP64_RTOL
        assert d["fp64_best_rel"] == min(
            abs(row["fd"] - d["ad64"]) / abs(d["ad64"]) for row in d["fp64_rows"]
        )


def test_ad32_gate_all_gated_directions(result: dict, gated: list[dict]) -> None:
    assert result["summary"]["ad32_gate_pass"] == len(gated)
    assert result["summary"]["ad32_max_rel"] <= AD32_RTOL
    for d in gated:
        assert d["ad32_gate_pass"] is True
        assert d["ad32_rel"] == abs(d["ad32"] - d["ad64"]) / abs(d["ad64"])
        assert d["ad32_rel"] <= AD32_RTOL


def test_floor_criterion_all_points(result: dict, gated: list[dict]) -> None:
    points = [p for d in gated for p in d["floor_points"]]
    assert len(points) == len(gated) * len(FP32_STEPS)
    assert result["summary"]["floor_gate_pass_points"] == len(points)
    assert result["summary"]["floor_max_ratio"] <= FLOOR_KAPPA
    for d in gated:
        assert d["floor_gate_pass"] is True
        for point in d["floor_points"]:
            assert point["pass"] is True
            assert point["ratio"] <= FLOOR_KAPPA


def test_floor_terms_are_consistent(gated: list[dict]) -> None:
    for d in gated:
        for point in d["floor_points"]:
            assert point["floor"] == pytest.approx(
                point["noise"] + point["truncation"], rel=1e-12, abs=0.0
            )
            assert point["floor_measured_only"] == pytest.approx(
                point["floor"] + point["adjoint"], rel=1e-12, abs=0.0
            )
            assert point["floor_full"] == pytest.approx(
                point["floor_measured_only"] + point["representability"], rel=1e-12, abs=0.0
            )
            assert point["noise"] == pytest.approx(
                d["sigma_f"] / (point["h"] * d["scale32"] * abs(d["ad64"])), rel=1e-12
            )
            assert point["representability"] == pytest.approx(
                d["eps32"] / (2.0 * point["h"]), rel=1e-12
            )
            assert point["error"] == pytest.approx(
                abs(d["fp32_rows"][FP32_STEPS.index(point["h"])]["fd"] - d["ad32"])
                / abs(d["ad64"]),
                rel=1e-12,
            )
            assert point["ratio"] == pytest.approx(point["error"] / point["floor"], rel=1e-12)
            assert point["ratio_full"] <= point["ratio"]


def test_sigma_f_matches_samples(result: dict) -> None:
    for d in result["directions"]:
        expected = math.sqrt(sum(s["abs_diff"] ** 2 for s in d["noise_samples"]) / 5)
        assert d["sigma_f"] == pytest.approx(expected, rel=1e-12)
        for sample in d["noise_samples"]:
            assert sample["abs_diff"] == pytest.approx(
                abs(sample["loss32"] - sample["loss64"]), rel=1e-12, abs=0.0
            )
        assert d["noise_samples"][0]["point"] == "base"
        assert d["noise_samples"][0]["loss32"] == d["loss32_base"]


def test_fd_rows_match_their_losses(result: dict) -> None:
    for d in result["directions"]:
        for row in d["fp64_rows"]:
            assert row["fd"] == pytest.approx(
                (row["loss_plus"] - row["loss_minus"]) / (2.0 * row["step"]), rel=1e-12
            )
            assert row["step"] == pytest.approx(row["h"] * d["scale64"], rel=1e-12)
        for row in d["fp32_rows"]:
            assert row["fd"] == pytest.approx(
                (row["loss_plus"] - row["loss_minus"]) / (2.0 * row["step"]), rel=1e-12
            )
            assert row["step"] == pytest.approx(row["h"] * d["scale32"], rel=1e-12)
        legacy = d["fd32_legacy"]
        assert legacy["h"] == pytest.approx(d["eps32"] ** (1.0 / 3.0), rel=1e-12)
        assert legacy["fd"] == pytest.approx(
            (legacy["loss_plus"] - legacy["loss_minus"]) / (2.0 * legacy["step"]), rel=1e-12
        )


# --------------------------------------------------------------------------
# detection power
# --------------------------------------------------------------------------


def test_injected_defect_detection(result: dict, gated: list[dict]) -> None:
    summary = result["summary"]
    catch = [row for d in gated for row in d["injected"] if row["delta"] in REQUIRED_CATCH]
    miss = [row for d in gated for row in d["injected"] if row["delta"] in REQUIRED_MISS]
    assert len(catch) == 3 * len(gated)
    assert len(miss) == 2 * len(gated)
    # the FP32-versus-FP64 adjoint gate flags every required defect
    assert all(row["ad32_gate_flags"] for row in catch)
    assert summary["ad32_gate_catches_required"] == summary["ad32_gate_required_rows"]
    # a defect far below the gate threshold is not flagged (no false alarm)
    tiny = [row for d in gated for row in d["injected"] if row["delta"] == 1e-5]
    assert all(not row["ad32_gate_flags"] for row in tiny)
    # the FD32 gate at the legacy tolerance misses every small defect in the
    # calibrated directions and flags a large one
    calibrated = [d for d in gated if not d["fd32_legacy"]["saturated"]]
    for d in calibrated:
        for row in d["injected"]:
            if row["delta"] in REQUIRED_MISS:
                assert not row["fd32_gate_flags"]
                assert row["fd32_legacy_rel"] <= FD32_LEGACY_RTOL
            if row["delta"] == 3e-2:
                assert row["fd32_gate_flags"]
    assert summary["fd32_gate_misses_calibrated"] == summary["fd32_gate_calibrated_rows"]
    large = [row for d in gated for row in d["injected"] if row["delta"] == 3e-2]
    assert summary["fd32_gate_flags_large_defect"] == sum(row["fd32_gate_flags"] for row in large)
    assert summary["fd32_gate_large_defect_rows"] == len(gated)
    # best-over-sweep FD32 is blind to every small defect in every direction
    assert all(not row["fd32_best_gate_flags"] for row in miss)
    assert summary["fd32_gate_best_sweep_misses_required"] == summary["fd32_gate_required_rows"]


def test_fd32_gate_saturation_is_reported(result: dict, gated: list[dict]) -> None:
    summary = result["summary"]
    saturated = [d["name"] for d in gated if d["fd32_legacy"]["saturated"]]
    assert summary["fd32_gate_saturated_directions"] == len(saturated)
    assert summary["fd32_gate_calibrated_directions"] == len(gated) - len(saturated)
    # the all-direction count is reported next to the calibrated count
    assert summary["fd32_gate_required_rows"] == 2 * len(gated)
    flagged_in_saturated = sum(
        row["fd32_gate_flags"]
        for d in gated
        if d["fd32_legacy"]["saturated"]
        for row in d["injected"]
        if row["delta"] in REQUIRED_MISS
    )
    saturated_rows = 2 * len(saturated)
    assert (
        summary["fd32_gate_misses_calibrated"] + saturated_rows - flagged_in_saturated
        == summary["fd32_gate_misses_required"]
    )
    for d in gated:
        legacy = d["fd32_legacy"]
        assert legacy["saturated"] is (legacy["rel_vs_ad32"] > FD32_LEGACY_RTOL)
        if legacy["saturated"]:
            # a saturated gate flags the unperturbed adjoint: no discrimination
            assert legacy["rel_vs_ad32"] > FD32_LEGACY_RTOL
            assert d["ad32_gate_pass"] is True


def test_weak_direction_is_informational(result: dict) -> None:
    weak = next(d for d in result["directions"] if d["name"] == "periodic_tau_weak")
    assert weak["informational"] is True
    strong = next(d for d in result["directions"] if d["name"] == "periodic_tau")
    # the near-null direction carries a much smaller derivative and a much
    # larger FP32 adjoint error, in natural rounding units
    assert abs(weak["ad64"]) < abs(strong["ad64"])
    assert weak["ad32_error_in_natural_units"] > strong["ad32_error_in_natural_units"]
    assert weak["ad32_error_in_natural_units"] > 1.0
    assert weak["natural_fp32_scale"] == pytest.approx(
        weak["eps32"] * abs(weak["loss64_base"]) / (weak["scale64"] * abs(weak["ad64"])),
        rel=1e-12,
    )


def test_quadratic_toy_matches_analytic_derivative(result: dict) -> None:
    toy = next(d for d in result["directions"] if d["name"] == "quadratic_toy")
    assert toy["informational"] is True
    assert toy["ad64"] == pytest.approx(6.8, rel=1e-13)
    assert toy["ad32"] == pytest.approx(6.8, rel=1e-6)
    assert toy["fp64_best_rel"] <= 1e-12
    # the full floor bounds the toy at every step
    assert toy["floor_full_pass"] is True
    assert toy["floor_full_max_ratio"] <= FLOOR_KAPPA
    # adding the perturbation-representability term can only lower the ratio
    assert toy["floor_full_max_ratio"] < toy["floor_max_ratio"]


# --------------------------------------------------------------------------
# independent re-derivation and fail-closed behaviour
# --------------------------------------------------------------------------


def test_verify_accepts_fresh_result(result: dict) -> None:
    assert verify(result) == []
    assert result["summary"]["verdict"] == "PASS"


def test_verify_detects_tampered_raw_loss(result: dict) -> None:
    payload = copy.deepcopy(result)
    payload["directions"][0]["fp32_rows"][3]["loss_plus"] += 1e-3
    problems = verify(payload)
    assert any("does not match its losses" in p for p in problems)


def test_verify_detects_tampered_summary(result: dict) -> None:
    payload = copy.deepcopy(result)
    payload["summary"]["floor_max_ratio"] = 0.5
    problems = verify(payload)
    assert any("summary floor_max_ratio" in p for p in problems)
    payload = copy.deepcopy(result)
    payload["summary"]["verdict"] = "FAIL"
    assert any("summary verdict" in p for p in verify(payload))


def test_verify_detects_tampered_gate_flag(result: dict) -> None:
    payload = copy.deepcopy(result)
    payload["directions"][2]["ad32_gate_pass"] = False
    assert any("ad32 gate flag mismatch" in p for p in verify(payload))
    payload = copy.deepcopy(result)
    payload["directions"][1]["floor_points"][4]["pass"] = False
    assert any("floor pass flag mismatch" in p for p in verify(payload))
    payload = copy.deepcopy(result)
    payload["directions"][1]["fd32_legacy"]["saturated"] = True
    assert any("saturation flag mismatch" in p for p in verify(payload))


def test_verify_detects_tampered_injected_row(result: dict) -> None:
    payload = copy.deepcopy(result)
    payload["directions"][0]["injected"][2]["fd32_gate_flags"] = True
    assert any("injected fd32_gate_flags mismatch" in p for p in verify(payload))


def test_verify_rejects_relaxed_thresholds(result: dict) -> None:
    for key, value in (
        ("ad32_rtol", 1e-2),
        ("fp64_rtol", 1e-3),
        ("floor_kappa", 1e3),
        ("fd32_legacy_rtol", 1.0),
    ):
        payload = copy.deepcopy(result)
        payload["thresholds"][key] = value
        assert any("differs from the predeclared constant" in p for p in verify(payload))


def test_verify_rejects_wrong_schema_and_sweep(result: dict) -> None:
    payload = copy.deepcopy(result)
    payload["schema"] = "something-else"
    assert verify(payload) == ["schema mismatch: 'something-else'"]
    payload = copy.deepcopy(result)
    payload["config"]["fp32_steps"] = [1e-2]
    assert any("fp32 step list" in p for p in verify(payload))


def test_non_finite_loss_is_rejected() -> None:
    def builder(dtype: torch.dtype):
        def loss(theta: torch.Tensor) -> torch.Tensor:
            return theta * float("nan")

        return loss, torch.tensor(0.8, dtype=dtype), torch.ones((), dtype=dtype)

    scenario = Scenario("nan", "x", "scalar", 1, (1, 1, 1), builder)
    with pytest.raises(FloatingPointError):
        measure(scenario)


def test_degenerate_base_point_or_direction_is_rejected() -> None:
    def zero_base(dtype: torch.dtype):
        def loss(theta: torch.Tensor) -> torch.Tensor:
            return theta.sum()

        return loss, torch.zeros((), dtype=dtype), torch.ones((), dtype=dtype)

    def zero_direction(dtype: torch.dtype):
        def loss(theta: torch.Tensor) -> torch.Tensor:
            return theta.sum()

        return loss, torch.tensor(0.8, dtype=dtype), torch.zeros((), dtype=dtype)

    with pytest.raises(ValueError, match="degenerate"):
        measure(Scenario("zero_base", "x", "scalar", 1, (1, 1, 1), zero_base))
    with pytest.raises(ValueError, match="degenerate"):
        measure(Scenario("zero_direction", "x", "scalar", 1, (1, 1, 1), zero_direction))
    loss, theta0, direction = _quadratic_toy(torch.float64)
    with pytest.raises(ValueError, match="degenerate"):
        _fd_row(loss, theta0, torch.zeros((), dtype=torch.float64), 1e-3, 1.0)


def test_fd_row_and_ad_on_quadratic() -> None:
    loss64, theta64, dir64 = _quadratic_toy(torch.float64)
    value, ad = _ad_directional(loss64, theta64, dir64)
    assert value == pytest.approx(1.0 + 2.0 * 0.8 + 3.0 * 0.8**2, rel=1e-14)
    assert ad == pytest.approx(6.8, rel=1e-13)
    row = _fd_row(loss64, theta64, dir64, 1e-3, value)
    assert row["fd"] == pytest.approx(6.8, rel=1e-9)
    assert row["fd_realised"] == pytest.approx(6.8, rel=1e-9)
    loss32, theta32, dir32 = _quadratic_toy(torch.float32)
    value32, ad32 = _ad_directional(loss32, theta32, dir32)
    assert ad32 == pytest.approx(6.8, rel=1e-6)
    row32 = _fd_row(loss32, theta32, dir32, 1e-2, value32)
    assert row32["fd"] == pytest.approx(6.8, rel=1e-4)
    assert row32["fd_realised"] == pytest.approx(6.8, rel=1e-4)


# --------------------------------------------------------------------------
# rendering, evidence and command line
# --------------------------------------------------------------------------


def test_markdown_tables_contain_all_directions(result: dict) -> None:
    text = markdown_tables(result)
    for scenario in SCENARIOS:
        assert f"| {scenario.name} |" in text
    assert "verdict PASS" in text


def test_committed_evidence_verifies() -> None:
    if not _EVIDENCE.exists():
        pytest.skip("evidence file not present in this checkout")
    payload = json.loads(_EVIDENCE.read_text(encoding="utf-8"))
    assert verify(payload) == []
    assert payload["summary"]["verdict"] == "PASS"
    assert payload["verify_mismatches"] == []


def test_cli_verify_roundtrip(result: dict, tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src")
    good = tmp_path / "good.json"
    good.write_text(json.dumps(result), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(_TOOL), "--verify", str(good)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "verify: 0 mismatches" in proc.stdout

    payload = copy.deepcopy(result)
    payload["directions"][0]["ad32"] *= 1.01
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(_TOOL), "--verify", str(bad)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 1
    assert "mismatches" in proc.stdout
