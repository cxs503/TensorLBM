"""Regression tests for singular-value rank semantics without LAPACK."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.linalg_safe import (
    _rank_f64_pure_torch,
    _singular_values_f64_pure_torch,
    rank_f64,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1229_1902_10_rank_fallback.py"
SPEC = importlib.util.spec_from_file_location("rank_fallback_benchmark", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def _disable_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "matrix_rank", unavailable)
    monkeypatch.setattr(torch.linalg, "svdvals", unavailable)


def _targeted_matrix(index: int) -> np.ndarray:
    rng = np.random.default_rng(benchmark.RANDOM_SEED)
    for current in range(index + 1):
        matrix = benchmark._scaled_rank_deficient_case(rng, max_dimension=20)
    assert current == index
    return matrix


@pytest.mark.parametrize("index", benchmark.TARGETED_INDICES)
def test_targeted_scaled_rank_deficient_cases(index: int) -> None:
    matrix = _targeted_matrix(index)
    reference = benchmark._reference_rank(matrix)
    assert benchmark._legacy_rank_f64_pure_torch(matrix) != reference
    assert _rank_f64_pure_torch(matrix) == reference


def test_random_rank_contract_fixed_family() -> None:
    report = benchmark.run_random_rank_cases(250)
    assert report["count"] == 250
    assert report["matches"] == 250
    assert report["legacy_matches"] < report["count"]
    assert report["mismatches"] == []
    assert report["passed"] is True


def test_singular_values_match_lapack_on_well_conditioned_cases() -> None:
    report = benchmark.run_singular_value_cases(200)
    assert report["count"] == 200
    assert report["max_relative_error"] <= benchmark.SINGULAR_REL_TOL
    assert report["passed"] is True


def test_explicit_tolerance_is_an_absolute_singular_value_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = np.diag([1.0, 1e-14, 0.0])
    _disable_lapack(monkeypatch)
    assert rank_f64(matrix, tol=1e-12) == 1
    assert rank_f64(matrix, tol=1e-16) == 2


def test_zero_matrix_has_rank_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_lapack(monkeypatch)
    assert rank_f64(np.zeros((5, 7))) == 0


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (0, 0)])
def test_empty_matrix_has_rank_zero(shape: tuple[int, int]) -> None:
    assert _rank_f64_pure_torch(np.empty(shape)) == 0


@pytest.mark.parametrize("shape", [(3, 11), (11, 3)])
def test_non_square_full_rank(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(sum(shape))
    matrix = rng.normal(size=shape)
    assert _rank_f64_pure_torch(matrix) == min(shape)


def test_rank_is_invariant_to_nonzero_row_and_column_scaling() -> None:
    rng = np.random.default_rng(77)
    matrix = rng.normal(size=(9, 13))
    matrix[4:] = 0.0
    scaled = matrix * np.geomspace(1e-8, 1e8, 9)[:, None]
    scaled = scaled * np.geomspace(1e-6, 1e6, 13)[None, :]
    assert _rank_f64_pure_torch(matrix) == _rank_f64_pure_torch(scaled)


def test_public_rank_f64_uses_fallback_without_lapack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = _targeted_matrix(1)
    reference = benchmark._reference_rank(matrix)
    _disable_lapack(monkeypatch)
    assert rank_f64(matrix) == reference


def test_singular_value_helper_returns_min_shape() -> None:
    rng = np.random.default_rng(5)
    for shape in ((4, 9), (9, 4), (6, 6)):
        values = _singular_values_f64_pure_torch(rng.normal(size=shape))
        assert values.shape == (min(shape),)
        assert bool(torch.all(values[:-1] >= values[1:]))


@pytest.mark.parametrize("tol", [-1.0, float("nan"), float("inf")])
def test_invalid_tolerance_is_rejected(tol: float) -> None:
    with pytest.raises(ValueError, match="tol"):
        rank_f64(np.eye(3), tol=tol)


def test_cli_writes_valid_json_and_exits_zero(tmp_path: Path) -> None:
    output = tmp_path / "rank-fallback.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output",
            str(output),
            "--random-cases",
            "20",
            "--singular-cases",
            "10",
        ],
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
    assert report["random_rank"]["matches"] == 20
    benchmark.validate_report(report)


def test_report_validator_rejects_relaxed_threshold() -> None:
    report = benchmark.build_report(random_cases=5, singular_cases=5)
    report["thresholds"]["singular_value_relative_error"] = 1e-6
    with pytest.raises(ValueError, match="thresholds"):
        benchmark.validate_report(report)
