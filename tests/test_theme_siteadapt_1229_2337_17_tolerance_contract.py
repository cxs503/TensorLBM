"""Regression tests for the strict real-scalar tolerance contract."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.linalg_safe import inverse_f64, rank_f64

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1229_2337_17_tolerance_contract.py"
SPEC = importlib.util.spec_from_file_location("tolerance_contract_benchmark", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


@pytest.mark.parametrize("helper", [inverse_f64, rank_f64], ids=["inverse", "rank"])
@pytest.mark.parametrize(
    "case_name,value",
    benchmark.INVALID_COMMON,
    ids=[case[0] for case in benchmark.INVALID_COMMON],
)
def test_invalid_common_tolerance_is_rejected_without_warning(
    helper, case_name: str, value
) -> None:
    matrix = benchmark.INVERSE_MATRIX if helper is inverse_f64 else benchmark.RANK_MATRIX
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="tol"):
            helper(matrix, tol=value)
    assert caught == [], f"{case_name}: unexpected warnings: {caught!r}"


@pytest.mark.parametrize(
    "case_name,value",
    benchmark.INVALID_INVERSE_ONLY,
    ids=[case[0] for case in benchmark.INVALID_INVERSE_ONLY],
)
def test_inverse_rejects_zero_and_none_tolerance(case_name: str, value) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="tol"):
            inverse_f64(benchmark.INVERSE_MATRIX, tol=value)
    assert caught == [], f"{case_name}: unexpected warnings: {caught!r}"


@pytest.mark.parametrize(
    "case_name,value",
    benchmark.VALID_INVERSE,
    ids=[case[0] for case in benchmark.VALID_INVERSE],
)
def test_valid_inverse_tolerance_is_bitwise_stable(case_name: str, value) -> None:
    reference = inverse_f64(benchmark.INVERSE_MATRIX)
    actual = inverse_f64(benchmark.INVERSE_MATRIX, tol=value)
    assert np.array_equal(actual, reference), case_name


@pytest.mark.parametrize(
    "case_name,value,expected",
    benchmark.VALID_RANK,
    ids=[case[0] for case in benchmark.VALID_RANK],
)
def test_valid_rank_tolerance_keeps_absolute_cutoff_semantics(
    case_name: str, value, expected: int
) -> None:
    assert rank_f64(benchmark.RANK_TOL_MATRIX, tol=value) == expected, case_name


def test_boolean_tolerance_cannot_accept_half_identity_inverse(monkeypatch: pytest.MonkeyPatch) -> None:
    garbage = torch.eye(2, dtype=torch.float64) * 0.5
    monkeypatch.setattr(torch.linalg, "inv", lambda *args, **kwargs: garbage.clone())
    monkeypatch.setattr(np.linalg, "inv", lambda *args, **kwargs: garbage.numpy().copy())
    with pytest.raises(ValueError, match="tol"):
        inverse_f64(benchmark.INVERSE_MATRIX, tol=True)


def test_boolean_tolerance_cannot_create_rank_false_pass() -> None:
    with pytest.raises(ValueError, match="tol"):
        rank_f64(benchmark.RANK_MATRIX, tol=True)


def test_valid_tolerance_still_rejects_untrustworthy_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    garbage = torch.eye(2, dtype=torch.float64) * 0.5
    monkeypatch.setattr(torch.linalg, "inv", lambda *args, **kwargs: garbage.clone())
    monkeypatch.setattr(np.linalg, "inv", lambda *args, **kwargs: garbage.numpy().copy())
    actual = inverse_f64(benchmark.INVERSE_MATRIX, tol=1e-10)
    assert np.array_equal(actual, np.eye(2, dtype=np.float64))


def test_no_lapack_valid_tolerance_paths_remain_available(monkeypatch: pytest.MonkeyPatch) -> None:
    inverse_reference = inverse_f64(benchmark.INVERSE_MATRIX, tol=1e-10)
    rank_reference = rank_f64(benchmark.RANK_TOL_MATRIX, tol=1e-12)

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "inv", unavailable)
    monkeypatch.setattr(np.linalg, "inv", unavailable)
    monkeypatch.setattr(torch.linalg, "matrix_rank", unavailable)
    assert np.array_equal(
        inverse_f64(benchmark.INVERSE_MATRIX, tol=np.float64(1e-10)), inverse_reference
    )
    assert rank_f64(benchmark.RANK_TOL_MATRIX, tol=np.float64(1e-12)) == rank_reference


def test_evidence_report_passes_and_has_expected_counts() -> None:
    report = benchmark.build_report()
    benchmark.validate_report(report)
    assert report["summary"] == {
        "invalid_cases": 48,
        "invalid_rejected_with_value_error": 48,
        "invalid_rejected_without_warnings": 48,
        "valid_inverse_cases": 6,
        "valid_inverse_bitwise_equal": True,
        "valid_rank_cases": 8,
        "valid_rank_passed": True,
        "no_lapack_passed": True,
        "counterexamples_blocked": True,
        "passed": True,
    }


@pytest.mark.parametrize(
    "mutation",
    [
        lambda report: report["invalid"][0].update(outcome="ACCEPTED"),
        lambda report: report["invalid"][0].update(warning_count=1),
        lambda report: report["valid"]["inverse"]["rows"][0].update(bitwise_equal=False),
        lambda report: report["valid"]["rank"]["rows"][0].update(passed=False),
        lambda report: report["no_lapack"].update(rank_equal=False),
        lambda report: report["counterexamples"]["garbage_inverse_with_boolean_tolerance"].update(
            outcome="ACCEPTED"
        ),
        lambda report: report["summary"].update(passed=False),
    ],
    ids=[
        "invalid_accepted",
        "invalid_warning",
        "valid_inverse_drift",
        "valid_rank_drift",
        "no_lapack_failure",
        "counterexample_accepted",
        "summary_false",
    ],
)
def test_report_validator_rejects_material_mutations(mutation) -> None:
    report = benchmark.build_report()
    mutation(report)
    with pytest.raises(ValueError):
        benchmark.validate_report(report)


def test_report_validator_does_not_mutate_input() -> None:
    report = benchmark.build_report()
    before = copy.deepcopy(report)
    benchmark.validate_report(report)
    assert report == before


def test_cli_check_writes_strict_json(tmp_path: Path) -> None:
    output = tmp_path / "tolerance-contract.json"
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
    report = json.loads(output.read_text(encoding="utf-8"))
    benchmark.validate_report(report)
    assert report["summary"]["passed"] is True
