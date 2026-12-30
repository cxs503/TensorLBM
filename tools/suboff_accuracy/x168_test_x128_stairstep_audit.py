"""Regression tests for the X168 independent audit of X128."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/suboff_accuracy"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import x168_x128_stairstep_audit as audit  # noqa: E402

EVIDENCE = ROOT / "docs/suboff_accuracy/X168_x128_stairstep_audit.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return audit._strict_load(EVIDENCE)


def test_real_evidence_passes_strict_gate(evidence: dict) -> None:
    assert audit.validate_evidence(evidence) == {
        "cases": 6,
        "force_rows": 3000,
        "not_stationary": 6,
    }


@pytest.mark.parametrize("key", [f"L{int(L)}_eps{eps:g}" for L, eps in audit.CASES])
def test_every_case_is_not_stationary(evidence: dict, key: str) -> None:
    stationarity = evidence["cases"][key]["stationarity"]
    assert stationarity["stationary"] is False
    assert stationarity["complete_ftt_blocks"] == 0
    assert stationarity["ci95_pct"] is None
    assert stationarity["warmup_flow_through"] < 2.0
    assert stationarity["sample_fraction"] < 0.20


@pytest.mark.parametrize("key", [f"L{int(L)}_eps{eps:g}" for L, eps in audit.CASES])
def test_independent_ct_matches_raw_force(evidence: dict, key: str) -> None:
    case = evidence["cases"][key]
    history = case["force_history"]
    cfg = case["config"]
    fx_final = history[-1][1]
    fx_used = fx_final if cfg["eps"] < 0.1 else -fx_final
    expected = audit._ct_from_fx(fx_used, cfg["L"], case["r_over_l"], cfg["u_in"], cfg["rho0"])
    assert audit._close(case["x128_style"]["C_T"], expected)
    tail_mean = sum(row[1] for row in history[-audit.TAIL_STEPS:]) / audit.TAIL_STEPS
    expected_tail = audit._ct_from_fx(tail_mean, cfg["L"], case["r_over_l"], cfg["u_in"], cfg["rho0"])
    assert audit._close(case["dense_tail"]["C_T"], expected_tail)


@pytest.mark.parametrize("key", [f"L{int(L)}_eps{eps:g}" for L, eps in audit.CASES])
def test_period2_metrics_match_raw_force(evidence: dict, key: str) -> None:
    case = evidence["cases"][key]
    expected = audit._period2(case["force_history"])
    for name, value in expected.items():
        assert audit._close(case["period2"][name], value)


def test_hard_case_has_large_period2_amplitude(evidence: dict) -> None:
    hard = [evidence["cases"][f"L{L}_eps1e-06"]["period2"] for L in (20, 30, 40)]
    assert all(item["relative_amplitude_pct"] > 100.0 for item in hard)
    assert all(item["sign_flip_fraction"] > 0.9 for item in hard)
    assert evidence["analysis"]["n_period2_relative_amplitude_gt_100pct"] >= 3


def test_x128_tail_mean_is_really_one_sample() -> None:
    # X128 logs 11 rows for 500 steps and keeps hist[-len(hist)//10:].
    logged_rows = 11
    tail_length = max(1, logged_rows // 10)
    assert tail_length == 1


def test_negative_power_law_has_no_finite_threshold() -> None:
    fit = audit._fit_power_law([20.0, 30.0, 40.0], [0.96, 0.98, 0.995])
    assert fit["p"] < 0.0
    assert fit["L_for_2pct"] is None


def test_positive_power_law_threshold_is_finite() -> None:
    fit = audit._fit_power_law([20.0, 30.0, 40.0], [0.20, 0.10, 0.05])
    assert fit["p"] > 0.0
    assert fit["L_for_2pct"] is not None and math.isfinite(fit["L_for_2pct"])


def test_leave_one_out_returns_three_slopes() -> None:
    slopes = audit._leave_one_out([20.0, 30.0, 40.0], [0.96, 0.98, 0.995])
    assert len(slopes) == 3
    assert all(math.isfinite(value) for value in slopes)


def test_mutation_audit_reproduces_legacy_false_accepts(evidence: dict) -> None:
    result = audit.mutation_audit(evidence)
    assert result["baseline_x128_summary_accepts"] is True
    assert result["n_mutations"] == 14
    assert result["n_x128_false_accepts"] == 14
    assert result["n_x168_strict_rejections"] == 14


@pytest.mark.parametrize("mutation", audit.MUTATIONS)
def test_legacy_summary_accepts_each_mutation(evidence: dict, mutation: str) -> None:
    mutated = audit.mutate_evidence(evidence, mutation)
    assert audit.x128_summary_accepts(audit._legacy_case_view(mutated)) is True


@pytest.mark.parametrize("mutation", audit.MUTATIONS)
def test_strict_gate_rejects_each_mutation(evidence: dict, mutation: str) -> None:
    mutated = audit.mutate_evidence(evidence, mutation)
    with pytest.raises((ValueError, KeyError, TypeError)):
        audit.validate_evidence(mutated)


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"lane":"X168","lane":"X128"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        audit._strict_load(path)


def test_strict_json_loader_rejects_nonfinite_constants(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value":NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        audit._strict_load(path)


def test_stationarity_uses_streamwise_domain_length(evidence: dict) -> None:
    case = evidence["cases"]["L40_eps0.5"]
    stationarity = case["stationarity"]
    assert stationarity["domain_Lf"] == 240.0
    assert audit._close(stationarity["ftt_steps"], 4000.0)
    assert audit._close(stationarity["total_flow_through"], 0.175)
    assert stationarity["additional_steps_to_10_ftt"] == 39300


def test_dense_tail_changes_all_reported_coefficients(evidence: dict) -> None:
    changes = [case["dense_tail"]["relative_change_from_x128"] for case in evidence["cases"].values()]
    assert all(change > 0.0 for change in changes)
    assert evidence["analysis"]["max_dense_tail_relative_change"] == max(changes)


@pytest.mark.parametrize("key", ["L20_eps0.5", "L30_eps0.5", "L40_eps0.5"])
def test_x128_default_reproduction_falsifies_prior_table_match(evidence: dict, key: str) -> None:
    row = evidence["x128_default_reproduction"][key]
    assert row["relative_difference"] > 0.10


def test_long_soft_runs_differ_from_prior_table(evidence: dict) -> None:
    for key in ("L20_eps0.5", "L30_eps0.5", "L40_eps0.5"):
        prior = evidence["prior_x128_reported"][key]
        current = evidence["cases"][key]["x128_style"]["C_T"]
        assert abs(current - prior) / abs(prior) > 0.10


def test_evidence_contains_no_remote_resource_use(evidence: dict) -> None:
    assert evidence["resources"]["remote_jobs"] == 0
    assert evidence["resources"]["gpu_jobs"] == 0
    assert evidence["resources"]["node_hours"] == 0.0
    assert evidence["resources"]["solver_steps"] == 4470
