"""Regression tests for extreme-scale numerical rank decisions."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.theme_siteadapt_1230_0753_29_rank import (
    _rank_threshold_f64,
    rank_f64_robust,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1230_1116_37_rank_scale.py"
SPEC = importlib.util.spec_from_file_location("rank_scale_regression", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


@pytest.mark.parametrize(
    "case", benchmark._targeted_cases(), ids=lambda row: str(row["name"])
)
def test_targeted_extreme_scale_matches_analytic_rank_on_both_paths(
    case: dict[str, object],
) -> None:
    matrix = np.asarray(case["matrix"], dtype=np.float64)
    expected = int(case["expected"])
    assert benchmark._reference_rank(matrix, case["tol"]) == expected
    assert rank_f64_robust(matrix, tol=case["tol"]) == expected
    with benchmark._without_svdvals():
        assert rank_f64_robust(matrix, tol=case["tol"]) == expected


def _tolerance_cases() -> list[tuple[str, np.ndarray, float, int]]:
    tiny = benchmark.MIN_SUBNORMAL
    huge_rank_one = np.full((2, 2), 1e308)
    huge_rank_three = (np.ones((3, 3)) - np.eye(3)) * 1e308
    tiny_rank_two = np.array(
        [[10.0, 1.0, 5.0], [10.0, 1.0, 5.0], [-7.0, -1.0, -4.0]],
        dtype=np.float64,
    ) * tiny
    tiny_rank_two_2x2 = np.array([[tiny, tiny], [tiny, -tiny]], dtype=np.float64)
    return [
        ("huge_rank1_zero_tol", huge_rank_one, 0.0, 1),
        ("huge_rank1_large_tol", huge_rank_one, 1e308, 1),
        ("huge_rank3_half_scale_tol", huge_rank_three, 5e307, 3),
        ("huge_rank3_max_float_tol", huge_rank_three, benchmark.MAX_FLOAT, 1),
        ("subnormal_rank2_zero_tol", tiny_rank_two, 0.0, 2),
        ("subnormal_rank2_min_tol", tiny_rank_two, tiny, 1),
        ("subnormal_rank2_2e_min_tol", tiny_rank_two, 1e-323, 1),
        ("subnormal_rank2_10e_min_tol", tiny_rank_two, 5e-323, 1),
        ("subnormal_rank2_20e_min_tol", tiny_rank_two, 1e-322, 0),
        ("subnormal_2x2_absolute_tol", tiny_rank_two_2x2, tiny, 2),
    ]


@pytest.mark.parametrize(
    "name,matrix,tol,expected",
    _tolerance_cases(),
    ids=[case[0] for case in _tolerance_cases()],
)
def test_explicit_absolute_tolerance_is_converted_to_normalized_units(
    name: str, matrix: np.ndarray, tol: float, expected: int
) -> None:
    assert benchmark._reference_rank(matrix, tol) == expected, name
    assert rank_f64_robust(matrix, tol=tol) == expected
    with benchmark._without_svdvals():
        assert rank_f64_robust(matrix, tol=tol) == expected


@pytest.mark.parametrize("exponent", benchmark.SCALE_EXPONENTS)
def test_fixed_seed_scale_family_has_zero_mismatches(exponent: int) -> None:
    mismatches: list[dict[str, object]] = []
    for base_case in benchmark._base_cases():
        matrix = np.ldexp(np.asarray(base_case["base"], dtype=np.float64), exponent)
        expected = benchmark._reference_rank(matrix)
        normal = rank_f64_robust(matrix)
        with benchmark._without_svdvals():
            fallback = rank_f64_robust(matrix)
        if normal != expected or fallback != expected:
            mismatches.append(
                {
                    "base_index": base_case["index"],
                    "expected": expected,
                    "normal": normal,
                    "fallback": fallback,
                }
            )
    assert mismatches == []


def test_legacy_control_reproduces_at_least_four_targeted_errors() -> None:
    errors = []
    for case in benchmark._targeted_cases():
        matrix = np.asarray(case["matrix"], dtype=np.float64)
        legacy = benchmark._legacy_rank_f64_robust(matrix, case["tol"])
        if legacy != int(case["expected"]):
            errors.append((case["name"], legacy, int(case["expected"])))
    assert len(errors) >= 4
    assert ("huge_rank1_2x2", 0, 1) in errors
    assert ("subnormal_rank2_3x3", 1, 2) in errors


def test_ordinary_scale_results_are_bitwise_rank_equivalent_to_control() -> None:
    rng = np.random.default_rng(20261230)
    for index in range(64):
        rows, columns = benchmark.DIMENSIONS[index % len(benchmark.DIMENSIONS)]
        matrix = rng.normal(size=(rows, columns))
        tol = (None, 0.0, 1e-12)[index % 3]
        assert rank_f64_robust(matrix, tol=tol) == benchmark._legacy_rank_f64_robust(
            matrix, tol=tol
        )


@pytest.mark.parametrize(
    "matrix",
    [
        np.full((2, 2), 1e308),
        np.array(
            [[10.0, 1.0, 5.0], [10.0, 1.0, 5.0], [-7.0, -1.0, -4.0]],
            dtype=np.float64,
        )
        * benchmark.MIN_SUBNORMAL,
    ],
    ids=["overflow_scale", "subnormal_scale"],
)
def test_extreme_scale_svd_receives_normalized_input(
    matrix: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = torch.linalg.svdvals
    observed: list[float] = []

    def recording(values: torch.Tensor) -> torch.Tensor:
        observed.append(float(values.abs().max().item()))
        return original(values)

    monkeypatch.setattr(torch.linalg, "svdvals", recording)
    rank_f64_robust(matrix)
    assert len(observed) == 1
    assert 0.0 < observed[0] <= 1.0


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0)])
def test_empty_matrix_rank_remains_zero(shape: tuple[int, int]) -> None:
    matrix = np.empty(shape)
    assert rank_f64_robust(matrix) == 0
    with benchmark._without_svdvals():
        assert rank_f64_robust(matrix) == 0


@pytest.mark.parametrize("shape", [(2, 2), (3, 5)])
def test_zero_matrix_rank_remains_zero(shape: tuple[int, int]) -> None:
    matrix = np.zeros(shape)
    assert rank_f64_robust(matrix) == 0
    with benchmark._without_svdvals():
        assert rank_f64_robust(matrix) == 0


def test_threshold_unit_conversion_matches_unscaled_arithmetic() -> None:
    values = torch.tensor([2.0, 1.0], dtype=torch.float64)
    scaled = _rank_threshold_f64(values, (2, 2), 1e308, value_scale=1e308)
    unscaled = _rank_threshold_f64(values, (2, 2), 1.0)
    assert scaled == unscaled
