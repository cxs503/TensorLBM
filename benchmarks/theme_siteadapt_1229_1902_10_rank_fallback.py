"""Reproduce the no-LAPACK rank fallback contract on fixed matrix families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorlbm.linalg_safe import (
    _singular_values_f64_pure_torch,
    rank_f64,
)

SCHEMA = "tensorlbm.siteadapt.rank-fallback/v1"
RANDOM_SEED = 0
SINGULAR_SEED = 123
RANK_REL_TOL = 0.0
SINGULAR_REL_TOL = 1e-12
TARGETED_INDICES = (0, 11, 15, 21, 23, 35, 39, 44, 48, 50)


def _scaled_rank_deficient_case(
    rng: np.random.Generator, *, max_dimension: int
) -> np.ndarray:
    rows, columns = (int(value) for value in rng.integers(1, max_dimension + 1, size=2))
    matrix = rng.normal(size=(rows, columns))
    rank = int(rng.integers(0, min(rows, columns) + 1))
    if rank < min(rows, columns):
        matrix[rank:] = 0.0
    matrix *= 10.0 ** rng.uniform(-12.0, 12.0, size=(rows, 1))
    matrix *= 10.0 ** rng.uniform(-12.0, 12.0, size=(1, columns))
    return matrix


def _legacy_rank_f64_pure_torch(matrix: np.ndarray) -> int:
    """Reproduce the pre-fix elimination-pivot rank baseline."""
    rows, columns = matrix.shape
    if rows == 0 or columns == 0:
        return 0
    work = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    scale = float(work.abs().max().item())
    if scale == 0.0:
        return 0
    tolerance = max(rows, columns) * torch.finfo(torch.float64).eps * scale
    rank = 0
    for column in range(columns):
        if rank == rows:
            break
        pivot_row = rank + int(torch.argmax(torch.abs(work[rank:, column])).item())
        if abs(float(work[pivot_row, column].item())) <= tolerance:
            continue
        if pivot_row != rank:
            work[[rank, pivot_row]] = work[[pivot_row, rank]]
        if rank + 1 < rows:
            factors = work[rank + 1 :, column] / work[rank, column]
            work[rank + 1 :, column:] -= factors[:, None] * work[rank, column:]
            work[rank + 1 :, column] = 0.0
        rank += 1
    return rank


def _fallback_rank(matrix: np.ndarray, tol: float | None = None) -> int:
    original = torch.linalg.matrix_rank

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    torch.linalg.matrix_rank = unavailable
    try:
        return rank_f64(matrix, tol=tol)
    finally:
        torch.linalg.matrix_rank = original


def _reference_rank(matrix: np.ndarray) -> int:
    return int(torch.linalg.matrix_rank(torch.tensor(matrix, dtype=torch.float64)))


def run_random_rank_cases(count: int) -> dict[str, object]:
    rng = np.random.default_rng(RANDOM_SEED)
    mismatches: list[dict[str, object]] = []
    legacy_mismatches: list[dict[str, object]] = []
    for index in range(count):
        matrix = _scaled_rank_deficient_case(rng, max_dimension=12)
        reference = _reference_rank(matrix)
        legacy = _legacy_rank_f64_pure_torch(matrix)
        fallback = _fallback_rank(matrix)
        if legacy != reference:
            legacy_mismatches.append(
                {
                    "index": index,
                    "shape": list(matrix.shape),
                    "reference": reference,
                    "legacy": legacy,
                }
            )
        if fallback != reference:
            mismatches.append(
                {
                    "index": index,
                    "shape": list(matrix.shape),
                    "reference": reference,
                    "fallback": fallback,
                }
            )
    return {
        "count": count,
        "matches": count - len(mismatches),
        "mismatches": mismatches,
        "legacy_matches": count - len(legacy_mismatches),
        "legacy_mismatches": legacy_mismatches,
        "max_dimension": 12,
        "row_column_scale_range": [1e-12, 1e12],
        "passed": not mismatches,
    }


def run_targeted_rank_cases() -> dict[str, object]:
    rng = np.random.default_rng(RANDOM_SEED)
    selected: dict[int, np.ndarray] = {}
    for index in range(max(TARGETED_INDICES) + 1):
        matrix = _scaled_rank_deficient_case(rng, max_dimension=20)
        if index in TARGETED_INDICES:
            selected[index] = matrix
    rows: list[dict[str, object]] = []
    for index, matrix in selected.items():
        reference = _reference_rank(matrix)
        legacy = _legacy_rank_f64_pure_torch(matrix)
        fallback = _fallback_rank(matrix)
        rows.append(
            {
                "index": index,
                "shape": list(matrix.shape),
                "reference": reference,
                "legacy": legacy,
                "fallback": fallback,
                "legacy_passed": legacy == reference,
                "passed": fallback == reference,
            }
        )
    return {
        "count": len(rows),
        "matches": sum(bool(row["passed"]) for row in rows),
        "legacy_matches": sum(bool(row["legacy_passed"]) for row in rows),
        "rows": rows,
        "passed": all(bool(row["passed"]) for row in rows),
    }


def run_singular_value_cases(count: int) -> dict[str, object]:
    rng = np.random.default_rng(SINGULAR_SEED)
    max_relative_error = 0.0
    for _ in range(count):
        rows, columns = (int(value) for value in rng.integers(1, 20, size=2))
        matrix = rng.normal(size=(rows, columns))
        reference = torch.linalg.svdvals(torch.tensor(matrix, dtype=torch.float64))
        fallback = _singular_values_f64_pure_torch(matrix)
        relative = (fallback - reference).abs() / reference.clamp_min(1e-300)
        max_relative_error = max(max_relative_error, float(relative.max().item()))
    return {
        "count": count,
        "max_relative_error": max_relative_error,
        "relative_tolerance": SINGULAR_REL_TOL,
        "passed": max_relative_error <= SINGULAR_REL_TOL,
    }


def build_report(random_cases: int, singular_cases: int) -> dict[str, object]:
    random_ranks = run_random_rank_cases(random_cases)
    targeted_ranks = run_targeted_rank_cases()
    singular_values = run_singular_value_cases(singular_cases)
    return {
        "schema": SCHEMA,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "random_rank": random_ranks,
        "targeted_rank": targeted_ranks,
        "singular_values": singular_values,
        "thresholds": {
            "rank_mismatches": RANK_REL_TOL,
            "singular_value_relative_error": SINGULAR_REL_TOL,
        },
        "passed": bool(
            random_ranks["passed"] and targeted_ranks["passed"] and singular_values["passed"]
        ),
    }


def validate_report(report: dict[str, object]) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    if report.get("thresholds") != {
        "rank_mismatches": RANK_REL_TOL,
        "singular_value_relative_error": SINGULAR_REL_TOL,
    }:
        raise ValueError("thresholds were changed")
    random_rank = report["random_rank"]
    targeted_rank = report["targeted_rank"]
    singular_values = report["singular_values"]
    if not isinstance(random_rank, dict) or not isinstance(targeted_rank, dict):
        raise ValueError("rank sections must be objects")
    if not isinstance(singular_values, dict):
        raise ValueError("singular-value section must be an object")
    if random_rank.get("matches") != random_rank.get("count"):
        raise ValueError("random rank mismatches remain")
    if random_rank.get("legacy_matches") != random_rank.get("count") - len(
        random_rank.get("legacy_mismatches", [])
    ):
        raise ValueError("legacy random-rank summary is inconsistent")
    if targeted_rank.get("matches") != targeted_rank.get("count"):
        raise ValueError("targeted rank mismatches remain")
    error = singular_values.get("max_relative_error")
    if not isinstance(error, (int, float)) or not np.isfinite(error):
        raise ValueError("singular-value error must be finite")
    if float(error) > SINGULAR_REL_TOL:
        raise ValueError("singular-value error gate failed")
    if report.get("passed") is not True:
        raise ValueError("overall passed flag is not true")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-cases", type=int, default=1000)
    parser.add_argument("--singular-cases", type=int, default=200)
    args = parser.parse_args()
    if args.random_cases < 1 or args.singular_cases < 1:
        parser.error("case counts must be positive")
    report = build_report(args.random_cases, args.singular_cases)
    validate_report(report)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "random_rank_matches": report["random_rank"]["matches"],
                "random_rank_count": report["random_rank"]["count"],
                "legacy_random_rank_matches": report["random_rank"]["legacy_matches"],
                "targeted_rank_matches": report["targeted_rank"]["matches"],
                "targeted_rank_count": report["targeted_rank"]["count"],
                "singular_value_max_relative_error": report["singular_values"][
                    "max_relative_error"
                ],
                "passed": report["passed"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
