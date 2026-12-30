#!/usr/bin/env python3
"""Reproduce malformed-SVD rank false accepts in the robust rank helper.

The reference is an independent float64 NumPy SVD after max-norm scaling.  It
is an algebraic rank reference, not an experimental validation.  The two
malformed backend arms model portability failures: a backend that silently
downcasts singular values to float32 and a backend that violates the documented
descending-order contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from tensorlbm import theme_siteadapt_1230_0753_29_rank as rank_module

SCHEMA = "tensorlbm.rank-svd-output-contract/1"
TASK_KEY = "theme-siteadapt-1230-1837-62"


def _reference_rank(matrix: np.ndarray) -> int:
    scale = float(np.max(np.abs(matrix)))
    work = matrix / scale if scale else matrix
    return int(np.linalg.matrix_rank(work))


def _cases() -> list[dict[str, object]]:
    eps = np.finfo(np.float64).eps
    return [
        {
            "name": "float32_downcast",
            "matrix": np.diag([1.0, 4.0 * eps * (1.0 + 1e-8)]),
            "backend": "float32",
            "transform": lambda values: values.to(torch.float32),
            "expect_fallback": True,
        },
        {
            "name": "unsorted_values",
            "matrix": np.diag([1.0, 1e-16, 0.0]),
            "backend": "unsorted",
            "transform": lambda values: values.flip(0),
            "expect_fallback": True,
        },
        {
            "name": "valid_float64_full",
            "matrix": np.diag([1.0, 1e-10, 0.0]),
            "backend": "float64",
            "transform": lambda values: values,
            "expect_fallback": False,
        },
        {
            "name": "valid_float64_deficient",
            "matrix": np.diag([1.0, 1e-16, 0.0]),
            "backend": "float64",
            "transform": lambda values: values,
            "expect_fallback": False,
        },
        {
            "name": "valid_float64_zero",
            "matrix": np.zeros((3, 3), dtype=np.float64),
            "backend": "float64",
            "transform": lambda values: values,
            "expect_fallback": False,
        },
        {
            "name": "valid_float64_rectangular",
            "matrix": np.arange(15, dtype=np.float64).reshape(3, 5) + 1.0,
            "backend": "float64",
            "transform": lambda values: values,
            "expect_fallback": False,
        },
    ]


def run() -> dict[str, object]:
    original_svdvals = torch.linalg.svdvals
    original_fallback = rank_module._singular_values_f64_pure_torch
    rows: list[dict[str, object]] = []
    try:
        for case in _cases():
            matrix = np.asarray(case["matrix"], dtype=np.float64)
            transform: Callable[[torch.Tensor], torch.Tensor] = case["transform"]  # type: ignore[assignment]
            backend_values: list[float] = []
            fallback_calls = 0

            def observed_svdvals(value: torch.Tensor) -> torch.Tensor:
                values = transform(original_svdvals(value))
                backend_values.extend(float(item) for item in values.detach().cpu().flatten().tolist())
                return values

            def observed_fallback(value: np.ndarray) -> torch.Tensor:
                nonlocal fallback_calls
                fallback_calls += 1
                return original_fallback(value)

            torch.linalg.svdvals = observed_svdvals  # type: ignore[assignment]
            rank_module._singular_values_f64_pure_torch = observed_fallback  # type: ignore[assignment]
            actual = int(rank_module.rank_f64_robust(matrix))
            expected = _reference_rank(matrix)
            expected_fallback = bool(case["expect_fallback"])
            rows.append(
                {
                    "name": case["name"],
                    "shape": list(matrix.shape),
                    "matrix": matrix.tolist(),
                    "backend": case["backend"],
                    "backend_values": backend_values,
                    "reference_rank": expected,
                    "actual_rank": actual,
                    "fallback_calls": fallback_calls,
                    "expect_fallback": expected_fallback,
                    "passed": actual == expected and fallback_calls == int(expected_fallback),
                }
            )
    finally:
        torch.linalg.svdvals = original_svdvals  # type: ignore[assignment]
        rank_module._singular_values_f64_pure_torch = original_fallback  # type: ignore[assignment]

    passed = sum(bool(row["passed"]) for row in rows)
    malformed = [row for row in rows if row["expect_fallback"]]
    false_accepts = sum(
        bool(row["actual_rank"] != row["reference_rank"]) for row in malformed
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "reference": {
            "method": "numpy.linalg.matrix_rank on max-normalized float64 matrix",
            "qualification": "independent algebraic reference; not experimental data",
        },
        "cases": rows,
        "summary": {
            "total": len(rows),
            "passed": passed,
            "failed": len(rows) - passed,
            "malformed_cases": len(malformed),
            "false_accepts": false_accepts,
            "disposition": "PASS" if passed == len(rows) else "REQUEST_CHANGES",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if report["summary"]["disposition"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
