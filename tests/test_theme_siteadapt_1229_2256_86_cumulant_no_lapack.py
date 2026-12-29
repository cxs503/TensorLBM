"""Regression and adversarial-validation tests for the D3Q27 no-LAPACK smoke."""

from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import sys
import textwrap
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).parents[1] / "tools" / "theme_siteadapt_1229_2256_86_cumulant_no_lapack.py"
SPEC = importlib.util.spec_from_file_location("cumulant_no_lapack_smoke", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = smoke
SPEC.loader.exec_module(smoke)


@pytest.fixture(scope="session")
def suite():
    captured = {}
    original = smoke._run_worker

    def capturing_worker(mode):
        report = original(mode)
        captured[mode] = report
        return report

    smoke._run_worker = capturing_worker
    try:
        report = smoke.run_suite()
    finally:
        smoke._run_worker = original
    return report, captured


def _check(report, name):
    return next(row for row in report["checks"] if row["name"] == name)


def test_suite_passes_all_eight_checks(suite):
    report, _ = suite
    smoke.validate_report(report)
    assert report["summary"] == {
        "overall": "PASS",
        "passed": 8,
        "failed": 0,
        "skipped": 0,
    }
    assert report["comparison"]["passed"] is True


def test_both_d3q27_bases_have_rank_27_and_tight_residuals(suite):
    report, _ = suite
    for index in (1, 2, 5, 6):
        metrics = report["checks"][index]["metrics"]
        assert metrics["rank"] == 27
        assert metrics["two_sided_residual_max"] <= smoke.TOLERANCE


def test_collision_is_finite_and_conserves_mass_and_momentum(suite):
    report, _ = suite
    for index in (3, 7):
        metrics = report["checks"][index]["metrics"]
        assert metrics["finite"] is True
        assert metrics["mass_relative_drift"] <= smoke.TOLERANCE
        assert metrics["momentum_relative_drift"] <= smoke.TOLERANCE


def test_no_lapack_worker_exercises_fallbacks_without_numpy_rank(suite):
    report, _ = suite
    calls = report["runtime_lapack_calls"]["no_lapack"]
    assert calls["torch.linalg.matrix_rank"] >= 2
    assert calls["numpy.linalg.matrix_rank"] == 0
    assert calls["torch.linalg.inv"] >= 1
    assert calls["numpy.linalg.inv"] >= 1


def test_control_and_no_lapack_results_agree_within_tolerance(suite):
    report, _ = suite
    comparison = report["comparison"]
    assert comparison["d3q27_inverse_relative_difference"] <= smoke.TOLERANCE
    assert comparison["cumulant_inverse_relative_difference"] <= smoke.TOLERANCE
    assert comparison["collision_output_relative_difference"] <= smoke.TOLERANCE


def test_validator_rejects_missing_cumulant_check(suite):
    _, workers = suite
    report = copy.deepcopy(workers["no_lapack"])
    report["checks"] = [row for row in report["checks"] if row["name"] != "cumulant_moment"]
    with pytest.raises(ValueError, match="check names"):
        smoke._validate_worker_report(report, "no_lapack")


def test_validator_rejects_rank_deficient_moment_matrix(suite):
    _, workers = suite
    report = copy.deepcopy(workers["no_lapack"])
    _check(report, "cumulant_moment")["metrics"]["rank"] = 26
    with pytest.raises(ValueError, match="cumulant_moment.rank"):
        smoke._validate_worker_report(report, "no_lapack")


def test_validator_rejects_excessive_inverse_residual(suite):
    _, workers = suite
    report = copy.deepcopy(workers["no_lapack"])
    _check(report, "d3q27_mrt")["metrics"]["two_sided_residual_max"] = 1e-6
    with pytest.raises(ValueError, match="d3q27_mrt.two_sided_residual_max"):
        smoke._validate_worker_report(report, "no_lapack")


def test_validator_rejects_nonfinite_collision(suite):
    _, workers = suite
    report = copy.deepcopy(workers["no_lapack"])
    _check(report, "collision")["metrics"]["finite"] = False
    with pytest.raises(ValueError, match="collision.finite"):
        smoke._validate_worker_report(report, "no_lapack")


def test_validator_rejects_mass_drift(suite):
    _, workers = suite
    report = copy.deepcopy(workers["no_lapack"])
    _check(report, "collision")["metrics"]["mass_relative_drift"] = 1e-6
    with pytest.raises(ValueError, match="collision.mass_relative_drift"):
        smoke._validate_worker_report(report, "no_lapack")


def test_validator_rejects_unexercised_fallback(suite):
    _, workers = suite
    report = copy.deepcopy(workers["no_lapack"])
    report["runtime_lapack_calls"] = {key: 0 for key in report["runtime_lapack_calls"]}
    with pytest.raises(ValueError, match="fallback.torch_rank_calls"):
        smoke._validate_worker_report(report, "no_lapack")


def test_validator_rejects_invalid_fallback_count_type(suite):
    _, workers = suite
    report = copy.deepcopy(workers["no_lapack"])
    report["runtime_lapack_calls"]["torch.linalg.matrix_rank"] = "4"
    with pytest.raises(ValueError, match="runtime_lapack_calls value"):
        smoke._validate_worker_report(report, "no_lapack")


def test_comparison_rejects_matrix_drift(suite):
    _, workers = suite
    no_lapack = copy.deepcopy(workers["no_lapack"])
    _check(no_lapack, "d3q27_mrt")["metrics"]["inverse_values"][0][0] += 1e-3
    comparison = smoke._build_comparison(workers["control"], no_lapack)
    assert comparison["passed"] is False


def test_comparison_rejects_collision_drift(suite):
    _, workers = suite
    no_lapack = copy.deepcopy(workers["no_lapack"])
    _check(no_lapack, "collision")["metrics"]["output_values"][0] += 1e-3
    comparison = smoke._build_comparison(workers["control"], no_lapack)
    assert comparison["passed"] is False


def test_report_validator_rejects_false_comparison(suite):
    report, _ = suite
    mutated = copy.deepcopy(report)
    mutated["comparison"]["passed"] = False
    with pytest.raises(ValueError, match="comparison.passed"):
        smoke.validate_report(mutated)


def test_matrix_builders_do_not_call_lapack_rank_directly():
    from tensorlbm import cumulant, d3q27

    for builder in (d3q27._build_d3q27_mrt_matrices, cumulant._build_moment_matrix):
        tree = ast.parse(textwrap.dedent(inspect.getsource(builder)))
        calls = {
            ast.unparse(node.func)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
        }
        assert "torch.linalg.matrix_rank" not in calls
        assert "np.linalg.matrix_rank" not in calls
        assert "rank_f64" in calls
