"""Tests for the X89 finite-difference truncation audit (no solver runs)."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tools.suboff_accuracy import x89_suboff_fd_truncation as x89  # noqa: E402


@pytest.fixture(scope="module")
def source():
    return x89.load_source()


@pytest.fixture(scope="module")
def evidence():
    return x89.build_evidence()


def test_design_has_126_points_and_42_fit_groups():
    assert len(x89.LENGTHS) * len(x89.PARAMS) * len(x89.H_VALUES) * len(x89.WINDOWS) == 126
    assert len(x89.LENGTHS) * len(x89.PARAMS) * len(x89.WINDOWS) == 42


def test_load_source_contract(source):
    assert source["schema"] == x89.SOURCE_SCHEMA
    assert len(source["runs"]) == 100
    assert len(source["elasticities"]) == 126
    assert source["design"]["params"] == list(x89.PARAMS)


def test_raw_force_lineage_is_reproduced(source):
    out = x89.validate_raw_lineage(source)
    assert out["pass"] is True
    assert out["run_count"] == 100
    assert out["max_fx_window_relative_difference"] <= x89.REL_TOL
    assert out["max_ct_window_relative_difference"] <= x89.REL_TOL


def test_all_126_point_elasticities_are_reproduced(source):
    out = x89.recompute_point_elasticities(source)
    assert out["row_count"] == 126
    assert out["max_published_relative_difference"] == 0.0
    assert out["max_point_lineage_relative_difference"] <= x89.REL_TOL
    assert out["pass"] is True


def test_published_elasticity_mutation_is_detected(source):
    mutated = copy.deepcopy(source)
    mutated["elasticities"][0]["log_central"] += 1.0e-6
    out = x89.recompute_point_elasticities(mutated)
    assert out["max_published_relative_difference"] > x89.REL_TOL
    assert out["pass"] is False


def test_point_ct_lineage_mutation_is_rejected(source):
    mutated = copy.deepcopy(source)
    mutated["elasticities"][0]["ct_base"] *= 1.000001
    with pytest.raises(ValueError, match="lineage"):
        x89.recompute_point_elasticities(mutated)


def test_missing_point_row_is_rejected(source):
    mutated = copy.deepcopy(source)
    mutated["elasticities"].pop()
    with pytest.raises(ValueError, match="missing elasticity"):
        x89.recompute_point_elasticities(mutated)


def test_duplicate_point_row_is_rejected(source):
    mutated = copy.deepcopy(source)
    mutated["elasticities"].append(copy.deepcopy(mutated["elasticities"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        x89.recompute_point_elasticities(mutated)


def test_raw_force_mutation_is_rejected(source):
    mutated = copy.deepcopy(source)
    mutated["runs"]["L12_base_start"]["fx_history"][-1][1] += 1.0e-6
    with pytest.raises(ValueError, match="raw force lineage"):
        x89.validate_raw_lineage(mutated)


def test_non_dense_force_history_is_rejected(source):
    mutated = copy.deepcopy(source)
    mutated["runs"]["L12_base_start"]["fx_history"][3][0] = 99
    with pytest.raises(ValueError, match="dense"):
        x89.validate_raw_lineage(mutated)


def test_inconsistent_ct_scale_is_rejected(source):
    mutated = copy.deepcopy(source)
    mutated["runs"]["L12_base_start"]["ct_window_means"]["tail20"] *= 1.000001
    with pytest.raises(ValueError, match="inconsistent fx/C_T"):
        x89.validate_raw_lineage(mutated)


def test_quadratic_h2_fit_recovers_intercept_and_coefficient():
    h = [0.01, 0.05, 0.10]
    e0 = 1.25
    coefficient = -3.5
    e = [e0 + coefficient * value * value for value in h]
    out = x89.fit_quadratic_h2(h, e)
    assert out["e0_fit"] == pytest.approx(e0, rel=1.0e-14)
    assert out["quadratic_coefficient"] == pytest.approx(coefficient, rel=1.0e-14)
    assert out["max_abs_residual"] == pytest.approx(0.0, abs=1.0e-14)
    assert out["r_squared"] == pytest.approx(1.0, abs=1.0e-14)


def test_quadratic_h2_fit_rejects_unsorted_steps():
    with pytest.raises(ValueError, match="strictly increasing"):
        x89.fit_quadratic_h2([0.05, 0.01, 0.10], [1.0, 2.0, 3.0])


def test_quadratic_h2_fit_requires_three_levels():
    with pytest.raises(ValueError, match="exactly three"):
        x89.fit_quadratic_h2([0.01, 0.05], [1.0, 2.0])


def test_richardson_extrapolation_is_exact_for_quadratic():
    h_fine = 0.01
    h_coarse = 0.05
    e0 = -0.75
    coefficient = 2.0
    e_fine = e0 + coefficient * h_fine**2
    e_coarse = e0 + coefficient * h_coarse**2
    out = x89.richardson_extrapolate(e_coarse, e_fine, h_coarse / h_fine)
    assert out == pytest.approx(e0, rel=1.0e-14)


def test_richardson_rejects_non_refining_ratio():
    with pytest.raises(ValueError, match="greater than one"):
        x89.richardson_extrapolate(1.0, 2.0, 1.0)


@pytest.mark.parametrize("order", [0.5, 1.0, 2.0, 3.0])
def test_observed_order_recovers_known_power(order):
    h = [0.01, 0.05, 0.10]
    e = [1.0 + 2.0 * value**order for value in h]
    assert x89.observed_order(h, e) == pytest.approx(order, rel=1.0e-10)


def test_observed_order_rejects_sign_inconsistent_differences():
    assert x89.observed_order([0.01, 0.05, 0.10], [1.0, 2.0, 1.5]) is None


def test_observed_order_rejects_zero_differences():
    assert x89.observed_order([0.01, 0.05, 0.10], [1.0, 1.0, 1.0]) is None


def test_analyze_group_recovers_synthetic_quadratic():
    e0 = 0.8
    coefficient = -1.5
    rows = {}
    for h in x89.H_VALUES:
        rows[(12, "eps", h, "tail20")] = {
            "length_lu": 12,
            "param": "eps",
            "h_rel": h,
            "window": "tail20",
            "log_central": e0 + coefficient * h * h,
        }
    out = x89.analyze_group(12, "tail20", "eps", rows)
    assert out["e0_fit"] == pytest.approx(e0, rel=1.0e-14)
    assert out["observed_order"] == pytest.approx(2.0, rel=1.0e-10)
    assert out["richardson_relative_disagreement"] == pytest.approx(0.0, abs=1.0e-14)
    assert out["quadratic_sign_consistent"] is True


def test_build_evidence_schema_and_scope(evidence):
    assert evidence["schema"] == x89.SCHEMA
    assert evidence["reproduction"]["row_count"] == 126
    assert len(evidence["groups"]) == 42
    assert len(evidence["rankings"]) == 6
    assert evidence["scope"]["solver_steps"] == 0
    assert evidence["scope"]["remote_jobs"] == 0
    assert evidence["scope"]["physical_accuracy_claim"] is False
    assert evidence["scope"]["all_source_runs_not_stationary"] is True


def test_predeclared_hypothesis_disposition_is_recorded(evidence):
    checks = evidence["summary"]["hypothesis_checks"]
    assert checks["H0_reproduction"] is True
    assert checks["H1_quadratic_step_response"] is False
    assert checks["H2_richardson_consistency"] is True
    assert checks["H3_eps_rank_after_extrapolation"] is True
    assert "H1_quadratic_step_response" in evidence["hypothesis_falsified"]


def test_eps_rank_is_stable_after_extrapolation(evidence):
    summary = evidence["summary"]
    assert summary["eps_top1_count_by_estimator"]["h2_fit"] == 6
    assert summary["eps_worst_rank_by_estimator"]["h2_fit"] == 1
    assert summary["ranking_order_change_count_vs_h1pct"]["h2_fit"] == 0


def test_richardson_consistency_matches_predeclared_count(evidence):
    summary = evidence["summary"]
    assert summary["richardson_relative_disagreement"]["count_le_2pct"] == 39
    assert summary["richardson_relative_disagreement"]["count_le_2pct"] >= 38


def test_step_shift_magnitude_matches_predeclared_thresholds(evidence):
    shift = evidence["summary"]["h10pct_shift_relative"]
    assert shift["median"] <= 0.01
    assert shift["p90"] <= 0.05
    assert shift["max"] > shift["p90"]


def test_check_evidence_passes_for_generated_file(evidence):
    saved = json.loads(x89.DEFAULT_OUT.read_text(encoding="utf-8"))
    assert x89._stable_payload(saved) == x89._stable_payload(evidence)
    result = x89.check_evidence()
    assert result["pass"] is True
    assert result["problems"] == []


def test_check_evidence_detects_summary_mutation(tmp_path):
    saved = json.loads(x89.DEFAULT_OUT.read_text(encoding="utf-8"))
    saved["summary"]["h10pct_shift_relative"]["median"] += 1.0
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    result = x89.check_evidence(path)
    assert result["pass"] is False
    assert "summary" in result["problems"]


def test_markdown_contains_required_numeric_sections(evidence):
    text = x89.render_markdown(evidence)
    assert "## Predeclared hypothesis checks" in text
    assert "## Truncation and extrapolation summary" in text
    assert "## Parameter decision table" in text
    assert "## Ranking stability" in text
    assert "Status: pending independent review." in text


def test_percentile_uses_linear_interpolation():
    assert x89._percentile([0.0, 10.0], 0.5) == pytest.approx(5.0)
    assert x89._percentile([0.0, 10.0], 0.9) == pytest.approx(9.0)


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), "bad"])
def test_finite_float_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        x89._finite_float(value, "value")


def test_cli_check_returns_zero(capsys):
    assert x89.main(["--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pass"] is True
    assert payload["reproduction_pass"] is True
