"""Regression tests for the two-sided inverse residual contract."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import tensorlbm.linalg_safe as linalg_safe
from tensorlbm.linalg_safe import inverse_f64

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "benchmarks"
    / "theme_siteadapt_1229_2009_64_inverse_residual_audit.py"
)
SPEC = importlib.util.spec_from_file_location("inverse_residual_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def full_report() -> dict[str, object]:
    return audit.build_report()


def test_fixed_counterexample_reproduces_one_sided_false_accept() -> None:
    fixed = audit._fixed_counterexample()
    assert fixed["exact_rank"] == 2
    assert fixed["left_residual"] == 0.0
    assert fixed["right_residual"] == 1.25
    assert fixed["legacy_one_sided_accepts"] is True
    assert fixed["public_rejects"] is True
    assert fixed["numpy_reproduces_fixture"] is True


def test_public_inverse_rejects_fixed_singular_counterexample() -> None:
    with pytest.raises(RuntimeError, match="two-sided identity residual"):
        inverse_f64(audit.FIXED_SINGULAR)


def test_two_sided_gate_rejects_garbage_backend_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args, **kwargs):
        raise RuntimeError("fallback unavailable")

    monkeypatch.setattr(
        torch.linalg,
        "inv",
        lambda value, **kwargs: torch.tensor(
            audit.FIXED_GARBAGE_INVERSE, dtype=torch.float64
        ),
    )
    monkeypatch.setattr(
        np.linalg,
        "inv",
        lambda value, **kwargs: audit.FIXED_GARBAGE_INVERSE.copy(),
    )
    monkeypatch.setattr(linalg_safe, "_inverse_f64_pure_torch", unavailable)

    with pytest.raises(RuntimeError, match="two-sided identity residual"):
        inverse_f64(audit.FIXED_SINGULAR)


def test_exact_rank_helper_needs_no_lapack() -> None:
    assert audit._exact_rank(audit.FIXED_SINGULAR) == 2
    assert audit._exact_rank(np.eye(5)) == 5
    assert audit._exact_rank(np.zeros((4, 6))) == 0


def test_singular_batch_is_exactly_rank_deficient_and_rejected(
    full_report: dict[str, object],
) -> None:
    report = full_report["singular_cases"]
    assert report["count"] == audit.SINGULAR_CASES
    assert report["rank_deficient_confirmed"] == audit.SINGULAR_CASES
    assert report["rejected"] == audit.SINGULAR_CASES
    assert report["accepted"] == []
    assert report["unexpected_errors"] == []


def test_well_conditioned_fallback_matches_lapack(
    full_report: dict[str, object],
) -> None:
    report = full_report["well_conditioned_cases"]
    assert report["completed"] == audit.WELL_CONDITIONED_CASES
    assert report["failures"] == []
    assert report["max_relative_frobenius_error"] <= audit.RELATIVE_TOL
    assert report["max_two_sided_residual"] <= audit.RESIDUAL_TOL


def test_d3q19_fallback_matches_lapack(
    full_report: dict[str, object],
) -> None:
    report = full_report["d3q19"]
    assert report["relative_frobenius_error"] <= audit.RELATIVE_TOL
    assert report["two_sided_residual"] <= audit.RESIDUAL_TOL


def test_full_report_passes_predeclared_contract(
    full_report: dict[str, object],
) -> None:
    assert full_report["passed"] is True
    audit.validate_report(full_report)


def test_report_validator_rejects_relaxed_threshold(full_report: dict[str, object]) -> None:
    report = copy.deepcopy(full_report)
    report["thresholds"]["relative_frobenius_error_max"] = 1e-6
    with pytest.raises(ValueError, match="thresholds"):
        audit.validate_report(report)


def test_report_validator_rejects_false_public_rejection(full_report: dict[str, object]) -> None:
    report = copy.deepcopy(full_report)
    report["fixed_counterexample"]["public_rejects"] = False
    with pytest.raises(ValueError, match="fail closed"):
        audit.validate_report(report)


def test_report_validator_rejects_incomplete_singular_batch(full_report: dict[str, object]) -> None:
    report = copy.deepcopy(full_report)
    report["singular_cases"]["rejected"] -= 1
    with pytest.raises(ValueError, match="fully rejected"):
        audit.validate_report(report)


def test_report_validator_rejects_excess_relative_error(full_report: dict[str, object]) -> None:
    report = copy.deepcopy(full_report)
    report["well_conditioned_cases"]["max_relative_frobenius_error"] = 2e-12
    with pytest.raises(ValueError, match="relative error"):
        audit.validate_report(report)


def test_report_validator_rejects_failed_report(full_report: dict[str, object]) -> None:
    report = copy.deepcopy(full_report)
    report["passed"] = False
    with pytest.raises(ValueError, match="not passed"):
        audit.validate_report(report)


def test_report_validator_rejects_singular_false_accept(full_report: dict[str, object]) -> None:
    report = copy.deepcopy(full_report)
    report["singular_cases"]["accepted"] = [{"index": 0}]
    with pytest.raises(ValueError, match="accepted"):
        audit.validate_report(report)


@pytest.mark.parametrize("tol", [-1.0, 0.0, float("nan"), float("inf")])
def test_inverse_rejects_invalid_tolerance(tol: float) -> None:
    with pytest.raises(ValueError, match="tol"):
        inverse_f64(np.eye(2), tol=tol)


def test_inverse_rejects_nonfinite_matrix() -> None:
    matrix = np.eye(2)
    matrix[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        inverse_f64(matrix)


def test_inverse_rejects_non_square_matrix() -> None:
    with pytest.raises(ValueError, match="square"):
        inverse_f64(np.ones((2, 3)))


def test_without_lapack_context_restores_backends() -> None:
    original_torch = torch.linalg.inv
    original_numpy = np.linalg.inv
    with audit._without_lapack():
        with pytest.raises(RuntimeError, match="LAPACK unavailable"):
            torch.linalg.inv(torch.eye(2))
        with pytest.raises(RuntimeError, match="LAPACK unavailable"):
            np.linalg.inv(np.eye(2))
    assert torch.linalg.inv is original_torch
    assert np.linalg.inv is original_numpy


def test_cli_writes_valid_json_and_exits_zero(tmp_path: Path) -> None:
    output = tmp_path / "inverse-residual.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] is True
    audit.validate_report(report)


def test_report_validator_does_not_mutate_input(
    full_report: dict[str, object],
) -> None:
    report = copy.deepcopy(full_report)
    before = copy.deepcopy(report)
    audit.validate_report(report)
    assert report == before
