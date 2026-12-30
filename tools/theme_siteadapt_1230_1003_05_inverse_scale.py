#!/usr/bin/env python3
"""Reproduce and verify extreme-scale no-LAPACK inverse rescaling."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from tensorlbm import linalg_safe
from tensorlbm.linalg_safe import inverse_f64

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "tensorlbm" / "linalg_safe.py"
RELATIVE_TOLERANCE = 1e-12
RESIDUAL_TOLERANCE = 1e-10
FAMILY_SIZE = 100
COUNTEREXAMPLES = 3


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _decimal_inverse(matrix: np.ndarray) -> np.ndarray:
    """Independent 80-digit equilibrated Gauss-Jordan reference."""
    n = matrix.shape[0]
    with localcontext() as context:
        context.prec = 80
        work = [
            [Decimal.from_float(float(matrix[i, j])) for j in range(n)]
            for i in range(n)
        ]
        row_scale = [max(abs(value) for value in row) or Decimal(1) for row in work]
        work = [[work[i][j] / row_scale[i] for j in range(n)] for i in range(n)]
        column_scale = [
            max(abs(work[i][j]) for i in range(n)) or Decimal(1)
            for j in range(n)
        ]
        work = [
            [work[i][j] / column_scale[j] for j in range(n)]
            for i in range(n)
        ]
        augmented = [
            work[i] + [Decimal(int(i == j)) for j in range(n)]
            for i in range(n)
        ]
        for column in range(n):
            pivot_row = max(
                range(column, n), key=lambda row: abs(augmented[row][column])
            )
            augmented[column], augmented[pivot_row] = (
                augmented[pivot_row],
                augmented[column],
            )
            pivot = augmented[column][column]
            if pivot == 0:
                raise RuntimeError("singular matrix")
            augmented[column] = [value / pivot for value in augmented[column]]
            for row in range(n):
                if row == column:
                    continue
                factor = augmented[row][column]
                if factor:
                    augmented[row] = [
                        augmented[row][j] - factor * augmented[column][j]
                        for j in range(2 * n)
                    ]
        return np.array(
            [
                [
                    float(
                        augmented[i][n + j]
                        / column_scale[i]
                        / row_scale[j]
                    )
                    for j in range(n)
                ]
                for i in range(n)
            ],
            dtype=np.float64,
        )


def _extreme_case(index: int) -> np.ndarray:
    """Build a finite matrix whose old two-step rescaling overflows."""
    n = 2 + index % 5
    delta = 2.0 ** -[10, 12, 14, 16][(index // 5) % 4]
    balanced = np.ones((n, n), dtype=np.float64)
    balanced.flat[:: n + 1] += delta
    row_exponent = 1023 - index % 3
    column_exponent = -1022 + index % 3
    row_scale = np.array(
        [2.0 ** (row_exponent - row % 2) for row in range(n)],
        dtype=np.float64,
    )
    column_scale = np.ones(n, dtype=np.float64)
    column_scale[1:] = 2.0**column_exponent
    return balanced * row_scale[:, None] * column_scale[None, :]


@contextmanager
def _without_lapack() -> Iterator[None]:
    """Fault-inject unavailable LAPACK entry points; keep the real fallback."""
    original_torch = torch.linalg.inv
    original_numpy = np.linalg.inv

    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("LAPACK unavailable")

    torch.linalg.inv = unavailable
    np.linalg.inv = unavailable
    try:
        yield
    finally:
        torch.linalg.inv = original_torch
        np.linalg.inv = original_numpy


def _legacy_rescaling_finite(matrix: np.ndarray) -> bool:
    row_scale, column_scale = linalg_safe._equilibration_scales(matrix)
    balanced = matrix / row_scale[:, None] / column_scale[None, :]
    balanced_inverse = np.linalg.inv(balanced)
    with np.errstate(over="ignore", invalid="ignore"):
        legacy = balanced_inverse / column_scale[:, None] / row_scale[None, :]
    return bool(np.all(np.isfinite(legacy)))


def _evaluate(matrix: np.ndarray) -> dict[str, object]:
    reference = _decimal_inverse(matrix)
    legacy_finite = _legacy_rescaling_finite(matrix)
    with _without_lapack():
        actual = inverse_f64(matrix)
    relative_error = float(
        np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    )
    residual = float(linalg_safe._residual(matrix, actual))
    return {
        "shape": list(matrix.shape),
        "matrix": matrix.tolist(),
        "legacy_rescaling_finite": legacy_finite,
        "fixed_finite": bool(np.all(np.isfinite(actual))),
        "relative_frobenius_error": relative_error,
        "equilibrated_two_sided_residual": residual,
        "accepted": bool(
            np.all(np.isfinite(actual))
            and relative_error <= RELATIVE_TOLERANCE
            and residual < RESIDUAL_TOLERANCE
        ),
    }


def run_audit() -> dict[str, object]:
    counterexamples = [_evaluate(_extreme_case(index)) for index in range(COUNTEREXAMPLES)]
    family = [_evaluate(_extreme_case(index)) for index in range(FAMILY_SIZE)]
    family_accepted = sum(bool(row["accepted"]) for row in family)
    counterexamples_accepted = sum(bool(row["accepted"]) for row in counterexamples)
    legacy_counterexample_failures = sum(
        not bool(row["legacy_rescaling_finite"]) for row in counterexamples
    )
    max_relative_error = max(
        float(row["relative_frobenius_error"]) for row in counterexamples + family
    )
    max_residual = max(
        float(row["equilibrated_two_sided_residual"])
        for row in counterexamples
        + family
    )
    passed = bool(
        legacy_counterexample_failures == COUNTEREXAMPLES
        and counterexamples_accepted == COUNTEREXAMPLES
        and family_accepted == FAMILY_SIZE
        and max_relative_error <= RELATIVE_TOLERANCE
        and max_residual < RESIDUAL_TOLERANCE
    )
    return {
        "schema": "extreme-scale-no-lapack-inverse-v1",
        "source_sha256": _sha256(SOURCE),
        "script_sha256": _sha256(Path(__file__)),
        "reference": {
            "qualification": (
                "independent 80-digit decimal equilibrated Gauss-Jordan "
                "inverse of each stored float64 matrix"
            ),
            "precision_digits": 80,
        },
        "thresholds": {
            "relative_frobenius_error_max": RELATIVE_TOLERANCE,
            "equilibrated_two_sided_residual_max_exclusive": RESIDUAL_TOLERANCE,
        },
        "counterexamples": counterexamples,
        "family": {
            "size": FAMILY_SIZE,
            "accepted": family_accepted,
            "rows": family,
        },
        "summary": {
            "legacy_counterexample_failures": legacy_counterexample_failures,
            "fixed_counterexamples_accepted": counterexamples_accepted,
            "family_accepted": family_accepted,
            "max_relative_frobenius_error": max_relative_error,
            "max_equilibrated_two_sided_residual": max_residual,
            "passed": passed,
        },
    }


def validate_report(report: dict[str, object]) -> None:
    summary = report["summary"]
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    family = report.get("family")
    if not isinstance(family, dict):
        raise ValueError("family must be an object")
    rows = family.get("rows")
    if not isinstance(rows, list) or len(rows) != FAMILY_SIZE:
        raise ValueError("family row count does not match the declared size")
    accepted = sum(bool(row.get("accepted")) for row in rows if isinstance(row, dict))
    if family.get("accepted") != accepted or accepted != FAMILY_SIZE:
        raise ValueError("family acceptance fields are inconsistent")
    counterexamples = report.get("counterexamples")
    if not isinstance(counterexamples, list) or len(counterexamples) != COUNTEREXAMPLES:
        raise ValueError("counterexample count does not match the declared size")
    expected = {
        "legacy_counterexample_failures": COUNTEREXAMPLES,
        "fixed_counterexamples_accepted": COUNTEREXAMPLES,
        "family_accepted": FAMILY_SIZE,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"unexpected {key}: {summary.get(key)!r}")
    relative_error = float(summary["max_relative_frobenius_error"])
    residual = float(summary["max_equilibrated_two_sided_residual"])
    if not np.isfinite(relative_error) or relative_error > RELATIVE_TOLERANCE:
        raise ValueError("relative Frobenius error exceeds threshold")
    if not np.isfinite(residual) or residual >= RESIDUAL_TOLERANCE:
        raise ValueError("two-sided residual exceeds threshold")
    if summary.get("passed") is not True:
        raise ValueError("report is not marked passed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", nargs="?", const="__new__")
    args = parser.parse_args()

    if args.check and args.check != "__new__":
        report = json.loads(Path(args.check).read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps(report["summary"], sort_keys=True))
        return 0

    report = run_audit()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.check:
        validate_report(report)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
