"""Regression tests for scale-equilibrated inverse verification."""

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
from tensorlbm.linalg_safe import (
    _equilibration_scales,
    _inverse_f64_pure_torch,
    _residual,
    inverse_f64,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "benchmarks"
    / "theme-siteadapt-1229-2159-45_inverse_scale_audit.py"
)
SPEC = importlib.util.spec_from_file_location("inverse_scale_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return audit.build_report()


def test_archived_before_evidence_records_false_rejection() -> None:
    path = (
        ROOT
        / "docs"
        / "evidence"
        / "theme-siteadapt-1229-2159-45"
        / "theme-siteadapt-1229-2159-45_before.json"
    )
    before = json.loads(path.read_text(encoding="utf-8"))
    assert before["summary"]["passed"] is False
    assert before["scaled"]["lapack"]["accepted"] == 5
    assert before["scaled"]["lapack"]["rejected"] == 95


def test_scaled_lapack_path_accepts_all(report: dict[str, object]) -> None:
    assert report["scaled"]["lapack"]["accepted"] == audit.SCALED_CASES
    assert report["scaled"]["lapack"]["rejected"] == 0
    assert report["scaled"]["lapack"]["failures"] == []


def test_scaled_fallback_path_accepts_all(report: dict[str, object]) -> None:
    assert report["scaled"]["fallback"]["accepted"] == audit.SCALED_CASES
    assert report["scaled"]["fallback"]["rejected"] == 0
    assert report["scaled"]["fallback"]["failures"] == []


def test_scaled_relative_error_is_bounded(report: dict[str, object]) -> None:
    for path in ("lapack", "fallback"):
        assert (
            report["scaled"][path]["max_relative_frobenius_error"]
            <= audit.RELATIVE_TOLERANCE
        )


def test_scaled_equilibrated_residual_is_bounded(
    report: dict[str, object],
) -> None:
    for path in ("lapack", "fallback"):
        assert (
            report["scaled"][path]["max_equilibrated_residual"]
            <= audit.RESIDUAL_TOLERANCE
        )


def test_singular_public_path_rejects_all(report: dict[str, object]) -> None:
    assert report["singular"]["public_rejected"] == audit.SINGULAR_CASES
    assert report["singular"]["accepted"] == []


def test_singular_fallback_path_rejects_all(report: dict[str, object]) -> None:
    assert report["singular"]["fallback_rejected"] == audit.SINGULAR_CASES


def test_fixed_singular_counterexample_is_rejected(
    report: dict[str, object],
) -> None:
    assert report["fixed_singular"]["reference_rank"] == 1
    assert report["fixed_singular"]["public_rejected"] is True
    with pytest.raises(RuntimeError, match="two-sided identity residual"):
        inverse_f64(audit.FIXED_SINGULAR)


def test_report_validator_accepts_full_pass(report: dict[str, object]) -> None:
    before = copy.deepcopy(report)
    audit.validate_report(report)
    assert report == before


def test_report_validator_rejects_relaxed_threshold(
    report: dict[str, object],
) -> None:
    changed = copy.deepcopy(report)
    changed["design"]["relative_frobenius_tolerance"] = 1e-6
    with pytest.raises(ValueError, match="design"):
        audit.validate_report(changed)


def test_report_validator_rejects_false_acceptance(
    report: dict[str, object],
) -> None:
    changed = copy.deepcopy(report)
    changed["scaled"]["lapack"]["accepted"] -= 1
    changed["scaled"]["lapack"]["rejected"] += 1
    with pytest.raises(ValueError, match="not all accepted"):
        audit.validate_report(changed)


def test_report_validator_rejects_tampered_row(report: dict[str, object]) -> None:
    changed = copy.deepcopy(report)
    changed["scaled"]["rows"][0]["fallback"]["accepted"] = False
    with pytest.raises(ValueError, match="row was not accepted"):
        audit.validate_report(changed)


def test_report_validator_rejects_nonfinite_metric(
    report: dict[str, object],
) -> None:
    changed = copy.deepcopy(report)
    changed["scaled"]["fallback"]["max_relative_frobenius_error"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        audit.validate_report(changed)


def test_report_validator_rejects_incomplete_singular_batch(
    report: dict[str, object],
) -> None:
    changed = copy.deepcopy(report)
    changed["singular"]["public_rejected"] -= 1
    with pytest.raises(ValueError, match="all singular"):
        audit.validate_report(changed)


def test_report_validator_rejects_false_summary(
    report: dict[str, object],
) -> None:
    changed = copy.deepcopy(report)
    changed["summary"]["passed"] = False
    with pytest.raises(ValueError, match="summary"):
        audit.validate_report(changed)


def test_public_inverse_uses_fallback_without_lapack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = audit._scaled_case(np.random.default_rng(audit.SEED))
    reference = audit._reference_inverse(matrix)

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "inv", unavailable)
    monkeypatch.setattr(np.linalg, "inv", unavailable)
    actual = inverse_f64(matrix)
    assert audit._relative_frobenius_error(actual, reference) <= (
        audit.RELATIVE_TOLERANCE
    )
    assert _residual(matrix, actual) <= audit.RESIDUAL_TOLERANCE


def test_garbage_backend_candidate_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    garbage = np.full_like(audit.FIXED_SINGULAR, 1e200)

    def unavailable(*args, **kwargs):
        raise RuntimeError("fallback unavailable")

    monkeypatch.setattr(
        torch.linalg,
        "inv",
        lambda value, **kwargs: torch.tensor(garbage, dtype=torch.float64),
    )
    monkeypatch.setattr(np.linalg, "inv", lambda value, **kwargs: garbage.copy())
    monkeypatch.setattr(linalg_safe, "_inverse_f64_pure_torch", unavailable)
    with pytest.raises(RuntimeError, match="two-sided identity residual"):
        inverse_f64(audit.FIXED_SINGULAR)


def test_equilibrated_residual_rejects_zero_and_nonfinite_inverse() -> None:
    assert _residual(audit.FIXED_SINGULAR, np.zeros((3, 3))) == 1.0
    assert _residual(audit.FIXED_SINGULAR, np.full((3, 3), np.nan)) == float("inf")


def test_equilibration_scales_are_positive_for_zero_rows_and_columns() -> None:
    matrix = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 0.0], [4.0, 0.0, 8.0]])
    row_scale, column_scale = _equilibration_scales(matrix)
    assert np.all(row_scale > 0.0)
    assert np.all(column_scale > 0.0)
    balanced = matrix / row_scale[:, None] / column_scale[None, :]
    assert np.all(np.isfinite(balanced))
    assert float(np.abs(balanced).max()) <= 1.0


def test_inverse_is_equivariant_under_diagonal_scaling() -> None:
    rng = np.random.default_rng(77)
    base = rng.normal(size=(6, 6)) + 3.0 * np.eye(6)
    row_scale = 10.0 ** rng.uniform(-12.0, 12.0, size=6)
    column_scale = 10.0 ** rng.uniform(-12.0, 12.0, size=6)
    matrix = base * row_scale[:, None] * column_scale[None, :]
    base_inverse = inverse_f64(base)
    expected = base_inverse / column_scale[:, None] / row_scale[None, :]
    actual = inverse_f64(matrix)
    assert audit._relative_frobenius_error(actual, expected) <= (
        audit.RELATIVE_TOLERANCE
    )


def test_pure_torch_fallback_rejects_zero_row() -> None:
    matrix = np.eye(4)
    matrix[2] = 0.0
    with pytest.raises(RuntimeError):
        _inverse_f64_pure_torch(matrix)


def test_cli_writes_valid_json_and_check_passes(tmp_path: Path) -> None:
    output = tmp_path / "inverse-scale.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output), "--check"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    audit.validate_report(result)
    assert result["summary"]["passed"] is True


def test_case_and_verdict_match_after_evidence(report: dict[str, object]) -> None:
    evidence = ROOT / "docs" / "evidence" / "theme-siteadapt-1229-2159-45"
    case = json.loads(
        (evidence / "theme-siteadapt-1229-2159-45_case.json").read_text(
            encoding="utf-8"
        )
    )
    verdict = json.loads(
        (evidence / "theme-siteadapt-1229-2159-45_verdict.json").read_text(
            encoding="utf-8"
        )
    )
    assert case["thresholds"]["relative_frobenius_error_max"] == (
        audit.RELATIVE_TOLERANCE
    )
    assert case["thresholds"]["equilibrated_residual_max"] == (
        audit.RESIDUAL_TOLERANCE
    )
    assert verdict["verdict"] == "PASS"
    assert verdict["metrics"]["lapack_accepted"] == audit.SCALED_CASES
    assert verdict["metrics"]["fallback_accepted"] == audit.SCALED_CASES
    assert verdict["metrics"]["singular_public_rejected"] == audit.SINGULAR_CASES
    assert verdict["source_sha256"] == report["source_sha256"]
    assert verdict["audit_sha256"] == report["audit_sha256"]
