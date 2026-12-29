"""Adversarial audit for the two-sided inverse residual contract.

The fixed singular counterexample reproduces a real one-sided false accept: a
broken backend returns huge entries whose left product cancels to zero while
the right product remains order one.  The audit also checks a deterministic
family of exactly singular matrices and well-conditioned matrices with both
LAPACK inverse entry points disabled.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from tensorlbm.linalg_safe import inverse_f64
from tensorlbm.solver3d import _M_D3Q19_DATA

RANDOM_SEED = 20261229
SINGULAR_CASES = 200
WELL_CONDITIONED_CASES = 300
RELATIVE_TOL = 1e-12
RESIDUAL_TOL = 1e-10

FIXED_SINGULAR = np.array(
    [[-5.0, 5.0, -3.0], [1.0, -1.0, 1.0], [-3.0, 3.0, -1.0]],
    dtype=np.float64,
)
# Regression fixture captured from the broken one-sided path.  Keeping the
# candidate explicit makes the audit independent of a particular LAPACK build.
FIXED_GARBAGE_INVERSE = np.array(
    [
        [1801439850948198.5, 3602879701896397.0, -1801439850948198.5],
        [1801439850948198.8, 3602879701896398.0, -1801439850948198.2],
        [0.25, 2.0, 0.25],
    ],
    dtype=np.float64,
)


def _relative_frobenius(actual: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def _left_residual(matrix: np.ndarray, inverse: np.ndarray) -> float:
    return float(np.abs(matrix @ inverse - np.eye(matrix.shape[0])).max())


def _right_residual(matrix: np.ndarray, inverse: np.ndarray) -> float:
    return float(np.abs(inverse @ matrix - np.eye(matrix.shape[0])).max())


def _two_sided_residual(matrix: np.ndarray, inverse: np.ndarray) -> float:
    return max(_left_residual(matrix, inverse), _right_residual(matrix, inverse))


def _exact_rank(matrix: np.ndarray) -> int:
    """Compute the rank of an integer-valued matrix without LAPACK."""
    rows = len(matrix)
    columns = len(matrix[0])
    work = [[Fraction(int(value)) for value in row] for row in matrix]
    rank = 0
    for column in range(columns):
        pivot = next(
            (row for row in range(rank, rows) if work[row][column] != 0), None
        )
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        pivot_value = work[rank][column]
        work[rank] = [value / pivot_value for value in work[rank]]
        for row in range(rows):
            if row == rank:
                continue
            factor = work[row][column]
            if factor != 0:
                work[row] = [
                    value - factor * pivot_value
                    for value, pivot_value in zip(work[row], work[rank])
                ]
        rank += 1
        if rank == rows:
            break
    return rank


@contextmanager
def _without_lapack() -> Iterator[None]:
    original_torch = torch.linalg.inv
    original_numpy = np.linalg.inv

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    torch.linalg.inv = unavailable
    np.linalg.inv = unavailable
    try:
        yield
    finally:
        torch.linalg.inv = original_torch
        np.linalg.inv = original_numpy


def _singular_case(index: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    dimensions = (3, 4, 5, 8, 12, 19)
    n = dimensions[index % len(dimensions)]
    construction = (index // len(dimensions)) % 4
    matrix = rng.integers(-7, 8, size=(n, n)).astype(np.float64)
    if construction == 0:
        matrix[-1] = matrix[0]
        name = "duplicate_row"
    elif construction == 1:
        matrix[:, -1] = matrix[:, 0]
        name = "duplicate_column"
    elif construction == 2:
        matrix[-1] = matrix[0] + 2.0 * matrix[1]
        name = "dependent_row"
    else:
        matrix[:, -1] = 2.0 * matrix[:, 0] - 3.0 * matrix[:, 1]
        name = "dependent_column"
    return matrix, name


def _well_conditioned_case(index: int, rng: np.random.Generator) -> np.ndarray:
    dimensions = (2, 3, 5, 8, 12, 19, 32)
    n = dimensions[index % len(dimensions)]
    return rng.normal(size=(n, n)) + float(n) * np.eye(n)


def _fixed_counterexample() -> dict[str, object]:
    left = _left_residual(FIXED_SINGULAR, FIXED_GARBAGE_INVERSE)
    right = _right_residual(FIXED_SINGULAR, FIXED_GARBAGE_INVERSE)
    public_error: str | None = None
    try:
        inverse_f64(FIXED_SINGULAR)
    except RuntimeError as error:
        public_error = type(error).__name__
    try:
        numpy_candidate = np.linalg.inv(FIXED_SINGULAR)
        numpy_reproduces = bool(
            np.array_equal(numpy_candidate, FIXED_GARBAGE_INVERSE)
        )
    except Exception:
        numpy_reproduces = False
    return {
        "matrix": FIXED_SINGULAR.tolist(),
        "exact_rank": _exact_rank(FIXED_SINGULAR),
        "garbage_inverse": FIXED_GARBAGE_INVERSE.tolist(),
        "garbage_inverse_max_abs": float(np.abs(FIXED_GARBAGE_INVERSE).max()),
        "left_residual": left,
        "right_residual": right,
        "legacy_one_sided_accepts": left < RESIDUAL_TOL,
        "public_rejects": public_error is not None,
        "public_error": public_error,
        "numpy_reproduces_fixture": numpy_reproduces,
    }


def _audit_singular_cases() -> dict[str, object]:
    rng = np.random.default_rng(RANDOM_SEED)
    rejected = 0
    rank_deficient_confirmed = 0
    accepted: list[dict[str, object]] = []
    unexpected_errors: list[dict[str, object]] = []
    for index in range(SINGULAR_CASES):
        matrix, construction = _singular_case(index, rng)
        rank = _exact_rank(matrix)
        if rank < matrix.shape[0]:
            rank_deficient_confirmed += 1
        try:
            inverse = inverse_f64(matrix)
        except RuntimeError:
            rejected += 1
        except Exception as error:
            unexpected_errors.append(
                {
                    "index": index,
                    "construction": construction,
                    "error": type(error).__name__,
                }
            )
        else:
            accepted.append(
                {
                    "index": index,
                    "construction": construction,
                    "exact_rank": rank,
                    "left_residual": _left_residual(matrix, inverse),
                    "right_residual": _right_residual(matrix, inverse),
                    "inverse_max_abs": float(np.abs(inverse).max()),
                }
            )
    return {
        "count": SINGULAR_CASES,
        "rank_deficient_confirmed": rank_deficient_confirmed,
        "rejected": rejected,
        "accepted": accepted,
        "unexpected_errors": unexpected_errors,
    }


def _audit_well_conditioned_cases() -> dict[str, object]:
    rng = np.random.default_rng(RANDOM_SEED + 1)
    relative_errors: list[float] = []
    residuals: list[float] = []
    failures: list[dict[str, object]] = []
    for index in range(WELL_CONDITIONED_CASES):
        matrix = _well_conditioned_case(index, rng)
        reference = np.linalg.inv(matrix)
        try:
            with _without_lapack():
                actual = inverse_f64(matrix)
        except Exception as error:
            failures.append({"index": index, "error": type(error).__name__})
            continue
        relative_errors.append(_relative_frobenius(actual, reference))
        residuals.append(_two_sided_residual(matrix, actual))
    return {
        "count": WELL_CONDITIONED_CASES,
        "completed": len(relative_errors),
        "max_relative_frobenius_error": max(relative_errors, default=None),
        "max_two_sided_residual": max(residuals, default=None),
        "failures": failures,
    }


def _audit_d3q19() -> dict[str, object]:
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = np.linalg.inv(matrix)
    with _without_lapack():
        actual = inverse_f64(matrix)
    return {
        "relative_frobenius_error": _relative_frobenius(actual, reference),
        "two_sided_residual": _two_sided_residual(matrix, actual),
    }


def build_report() -> dict[str, object]:
    fixed = _fixed_counterexample()
    singular = _audit_singular_cases()
    well_conditioned = _audit_well_conditioned_cases()
    d3q19 = _audit_d3q19()
    passed = (
        fixed["exact_rank"] == 2
        and fixed["legacy_one_sided_accepts"] is True
        and fixed["right_residual"] >= 1.0
        and fixed["public_rejects"] is True
        and singular["rank_deficient_confirmed"] == SINGULAR_CASES
        and singular["rejected"] == SINGULAR_CASES
        and singular["accepted"] == []
        and singular["unexpected_errors"] == []
        and well_conditioned["completed"] == WELL_CONDITIONED_CASES
        and well_conditioned["failures"] == []
        and well_conditioned["max_relative_frobenius_error"] <= RELATIVE_TOL
        and well_conditioned["max_two_sided_residual"] <= RESIDUAL_TOL
        and d3q19["relative_frobenius_error"] <= RELATIVE_TOL
        and d3q19["two_sided_residual"] <= RESIDUAL_TOL
    )
    return {
        "task_key": "theme-siteadapt-1229-2009-64",
        "random_seed": RANDOM_SEED,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "fixed_counterexample": fixed,
        "singular_cases": singular,
        "well_conditioned_cases": well_conditioned,
        "d3q19": d3q19,
        "thresholds": {
            "relative_frobenius_error_max": RELATIVE_TOL,
            "two_sided_residual_max": RESIDUAL_TOL,
            "singular_cases": SINGULAR_CASES,
            "well_conditioned_cases": WELL_CONDITIONED_CASES,
        },
        "passed": passed,
    }


def validate_report(report: dict[str, object]) -> None:
    thresholds = report["thresholds"]
    if thresholds != {
        "relative_frobenius_error_max": RELATIVE_TOL,
        "two_sided_residual_max": RESIDUAL_TOL,
        "singular_cases": SINGULAR_CASES,
        "well_conditioned_cases": WELL_CONDITIONED_CASES,
    }:
        raise ValueError("thresholds do not match the predeclared contract")
    fixed = report["fixed_counterexample"]
    if fixed["exact_rank"] != 2 or fixed["legacy_one_sided_accepts"] is not True:
        raise ValueError("fixed counterexample is not the predeclared case")
    if fixed["right_residual"] < 1.0 or fixed["public_rejects"] is not True:
        raise ValueError("fixed counterexample did not fail closed")
    singular = report["singular_cases"]
    if singular["rank_deficient_confirmed"] != SINGULAR_CASES:
        raise ValueError("singular batch is not exactly rank deficient")
    if singular["rejected"] != SINGULAR_CASES:
        raise ValueError("singular batch was not fully rejected")
    if singular["accepted"] or singular["unexpected_errors"]:
        raise ValueError("singular batch contains accepted or malformed cases")
    well_conditioned = report["well_conditioned_cases"]
    if well_conditioned["completed"] != WELL_CONDITIONED_CASES:
        raise ValueError("well-conditioned batch is incomplete")
    if well_conditioned["failures"]:
        raise ValueError("well-conditioned batch contains failures")
    if well_conditioned["max_relative_frobenius_error"] > RELATIVE_TOL:
        raise ValueError("well-conditioned relative error exceeds tolerance")
    if well_conditioned["max_two_sided_residual"] > RESIDUAL_TOL:
        raise ValueError("well-conditioned residual exceeds tolerance")
    d3q19 = report["d3q19"]
    if d3q19["relative_frobenius_error"] > RELATIVE_TOL:
        raise ValueError("D3Q19 relative error exceeds tolerance")
    if d3q19["two_sided_residual"] > RESIDUAL_TOL:
        raise ValueError("D3Q19 residual exceeds tolerance")
    if report["passed"] is not True:
        raise ValueError("report is not passed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report()
    validate_report(report)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
