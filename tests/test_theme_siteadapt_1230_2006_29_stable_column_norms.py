"""Regressions for stable no-LAPACK Jacobi column norms."""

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

from tensorlbm import linalg_safe
from tensorlbm.solver3d import _M_D3Q19_DATA
from tensorlbm.theme_siteadapt_1230_0753_29_rank import (
    _singular_values_f64_pure_torch as robust_singular_values,
)
from tensorlbm.theme_siteadapt_1230_0753_29_rank import (
    rank_f64_robust,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1230_2006_29_stable_column_norms.py"
SPEC = importlib.util.spec_from_file_location("stable_column_norm_benchmark", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


@pytest.mark.parametrize("case", benchmark._cases(), ids=lambda row: str(row["name"]))
def test_compatibility_rank_matches_analytic_without_lapack(
    case: dict[str, object],
) -> None:
    matrix = np.asarray(case["matrix"], dtype=np.float64)
    reference = int(np.linalg.matrix_rank(matrix, tol=0.0))
    with benchmark._without_lapack():
        actual = int(linalg_safe.rank_f64(matrix, tol=0.0))
    assert reference == int(case["expected_rank"]) == actual


@pytest.mark.parametrize("case", benchmark._cases(), ids=lambda row: str(row["name"]))
def test_both_fallbacks_preserve_tiny_singular_values(
    case: dict[str, object],
) -> None:
    matrix = np.asarray(case["matrix"], dtype=np.float64)
    reference = np.linalg.svd(matrix, compute_uv=False)
    compatibility = linalg_safe._singular_values_f64_pure_torch(matrix).numpy()
    robust = robust_singular_values(matrix).numpy()
    assert benchmark._singular_value_metrics(compatibility, reference)["matches"]
    assert benchmark._singular_value_metrics(robust, reference)["matches"]


def test_d3q19_rank_unchanged_without_lapack() -> None:
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    with benchmark._without_lapack():
        assert linalg_safe.rank_f64(matrix) == 19
        assert rank_f64_robust(matrix) == 19


def test_random_ordinary_scale_regression() -> None:
    report = benchmark._random_regression()
    assert report["passed"] is True
    assert report["mismatches"] == []
    assert (
        report["max_relative_frobenius_error"]
        <= benchmark.MAX_RANDOM_RELATIVE_FROBENIUS_ERROR
    )


def test_report_validator_accepts_current_source() -> None:
    report = benchmark.evaluate()
    benchmark.validate_report(report)
    assert report["summary"]["passed"] is True


def test_report_validator_rejects_tampered_summary() -> None:
    report = copy.deepcopy(benchmark.evaluate())
    report["summary"]["rank_mismatches"] = 1
    with pytest.raises(ValueError, match="rank mismatch"):
        benchmark.validate_report(report)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_writes_complete_report_and_exits_zero(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    completed = _run_cli("--output", str(output))
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"] == {
        "total_cases": 16,
        "rank_mismatches": 0,
        "compatibility_svd_mismatches": 0,
        "robust_svd_mismatches": 0,
        "d3q19_compatibility_rank": 19,
        "d3q19_robust_rank": 19,
        "passed": True,
    }
