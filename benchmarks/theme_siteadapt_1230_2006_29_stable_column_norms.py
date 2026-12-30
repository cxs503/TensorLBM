#!/usr/bin/env python3
"""Regression probe for stable no-LAPACK Jacobi column norms.

The public compatibility rank helper mirrors ``torch.linalg.matrix_rank``.
With an explicit zero tolerance, every nonzero singular value counts.  The
pure-torch fallback previously squared column entries before taking norms, so
nonzero columns below about 2.2e-162 were flushed to zero.  This probe checks
both diagonal and correlated tiny-column cases against independent NumPy SVD
references and the analytic rank.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm import linalg_safe  # noqa: E402
from tensorlbm.solver3d import _M_D3Q19_DATA  # noqa: E402
from tensorlbm.theme_siteadapt_1230_0753_29_rank import (  # noqa: E402
    _singular_values_f64_pure_torch as robust_singular_values,
)
from tensorlbm.theme_siteadapt_1230_0753_29_rank import (  # noqa: E402
    rank_f64_robust,
)

TASK_KEY = "theme-siteadapt-1230-2006-29"
MIN_SUBNORMAL = float(np.nextafter(0.0, 1.0))
X_VALUES = (
    1e-162,
    1e-170,
    1e-200,
    1e-250,
    1e-300,
    1e-320,
    MIN_SUBNORMAL,
    math.sqrt(MIN_SUBNORMAL) / 2.0,
)
MAX_RELATIVE_LARGEST_ERROR = 1e-12
MAX_SMALL_ULPS = 4
RANDOM_CASES = 32
MAX_RANDOM_RELATIVE_FROBENIUS_ERROR = 1e-10


@contextlib.contextmanager
def _without_lapack() -> Iterator[None]:
    """Disable the LAPACK-backed rank and singular-value entry points."""

    original_rank = torch.linalg.matrix_rank
    original_svdvals = torch.linalg.svdvals

    def unavailable(*args: object, **kwargs: object) -> torch.Tensor:
        raise RuntimeError("LAPACK unavailable for fallback regression")

    torch.linalg.matrix_rank = unavailable
    torch.linalg.svdvals = unavailable
    try:
        yield
    finally:
        torch.linalg.matrix_rank = original_rank
        torch.linalg.svdvals = original_svdvals


def _cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for index, value in enumerate(X_VALUES):
        cases.append(
            {
                "name": f"diagonal_{index}",
                "kind": "diagonal",
                "x": value,
                "matrix": np.diag([1.0, value]),
                "expected_rank": 2,
            }
        )
        cases.append(
            {
                "name": f"correlated_{index}",
                "kind": "correlated",
                "x": value,
                "matrix": np.array([[1.0, 0.0, 0.0], [0.0, value, value]]),
                "expected_rank": 2,
            }
        )
    return cases


def _singular_value_metrics(
    actual: np.ndarray, reference: np.ndarray
) -> dict[str, float | bool]:
    largest = float(reference[0])
    largest_relative_error = float(abs(actual[0] - reference[0]) / largest)
    small = float(reference[1])
    spacing = float(np.spacing(small)) if small > 0.0 else MIN_SUBNORMAL
    small_ulps = float(abs(actual[1] - small) / spacing)
    return {
        "largest_relative_error": largest_relative_error,
        "small_ulps": small_ulps,
        "matches": bool(
            largest_relative_error <= MAX_RELATIVE_LARGEST_ERROR
            and actual[1] > 0.0
            and small_ulps <= MAX_SMALL_ULPS
        ),
    }


def _random_regression() -> dict[str, object]:
    rng = np.random.default_rng(200629)
    mismatches: list[dict[str, object]] = []
    max_relative_error = 0.0
    for index in range(RANDOM_CASES):
        rows = 2 + index % 6
        columns = 2 + (index * 3) % 7
        matrix = rng.normal(size=(rows, columns))
        reference = np.linalg.svd(matrix, compute_uv=False)
        for name, function in (
            ("compatibility", linalg_safe._singular_values_f64_pure_torch),
            ("robust", robust_singular_values),
        ):
            actual = function(matrix).numpy()
            relative = float(
                np.linalg.norm(actual - reference[: actual.size])
                / np.linalg.norm(reference[: actual.size])
            )
            max_relative_error = max(max_relative_error, relative)
            if relative > MAX_RANDOM_RELATIVE_FROBENIUS_ERROR:
                mismatches.append(
                    {"index": index, "path": name, "relative_error": relative}
                )
    return {
        "cases": RANDOM_CASES,
        "paths_per_case": 2,
        "max_relative_frobenius_error": max_relative_error,
        "mismatches": mismatches,
        "passed": not mismatches
        and max_relative_error <= MAX_RANDOM_RELATIVE_FROBENIUS_ERROR,
    }


def evaluate() -> dict[str, object]:
    records: list[dict[str, object]] = []
    with _without_lapack():
        for case in _cases():
            matrix = np.asarray(case["matrix"], dtype=np.float64)
            reference = np.linalg.svd(matrix, compute_uv=False)
            reference_rank = int(np.linalg.matrix_rank(matrix, tol=0.0))
            compatibility_rank = int(linalg_safe.rank_f64(matrix, tol=0.0))
            compatibility_values = linalg_safe._singular_values_f64_pure_torch(
                matrix
            ).numpy()
            robust_values = robust_singular_values(matrix).numpy()
            compatibility_metrics = _singular_value_metrics(
                compatibility_values, reference
            )
            robust_metrics = _singular_value_metrics(robust_values, reference)
            records.append(
                {
                    "name": case["name"],
                    "kind": case["kind"],
                    "x": float(case["x"]),
                    "shape": list(matrix.shape),
                    "expected_rank": int(case["expected_rank"]),
                    "reference_rank": reference_rank,
                    "compatibility_rank": compatibility_rank,
                    "rank_matches": bool(
                        reference_rank
                        == int(case["expected_rank"])
                        == compatibility_rank
                    ),
                    "reference_singular_values": reference.tolist(),
                    "compatibility_singular_values": compatibility_values.tolist(),
                    "robust_singular_values": robust_values.tolist(),
                    "compatibility_singular_values_match": compatibility_metrics[
                        "matches"
                    ],
                    "robust_singular_values_match": robust_metrics["matches"],
                    "compatibility_largest_relative_error": compatibility_metrics[
                        "largest_relative_error"
                    ],
                    "compatibility_small_ulps": compatibility_metrics["small_ulps"],
                    "robust_largest_relative_error": robust_metrics[
                        "largest_relative_error"
                    ],
                    "robust_small_ulps": robust_metrics["small_ulps"],
                }
            )

        d3q19 = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
        d3q19_compatibility_rank = int(linalg_safe.rank_f64(d3q19))
        d3q19_robust_rank = int(rank_f64_robust(d3q19))

    random_regression = _random_regression()
    rank_mismatches = sum(not bool(row["rank_matches"]) for row in records)
    compatibility_svd_mismatches = sum(
        not bool(row["compatibility_singular_values_match"]) for row in records
    )
    robust_svd_mismatches = sum(
        not bool(row["robust_singular_values_match"]) for row in records
    )
    passed = bool(
        rank_mismatches == 0
        and compatibility_svd_mismatches == 0
        and robust_svd_mismatches == 0
        and d3q19_compatibility_rank == 19
        and d3q19_robust_rank == 19
        and random_regression["passed"]
    )
    return {
        "task_key": TASK_KEY,
        "thresholds": {
            "max_relative_largest_singular_value_error": MAX_RELATIVE_LARGEST_ERROR,
            "max_small_singular_value_ulps": MAX_SMALL_ULPS,
            "random_cases": RANDOM_CASES,
            "max_random_relative_frobenius_error": MAX_RANDOM_RELATIVE_FROBENIUS_ERROR,
            "d3q19_rank": 19,
        },
        "cases": records,
        "random_regression": random_regression,
        "summary": {
            "total_cases": len(records),
            "rank_mismatches": rank_mismatches,
            "compatibility_svd_mismatches": compatibility_svd_mismatches,
            "robust_svd_mismatches": robust_svd_mismatches,
            "d3q19_compatibility_rank": d3q19_compatibility_rank,
            "d3q19_robust_rank": d3q19_robust_rank,
            "passed": passed,
        },
    }


def validate_report(report: dict[str, object]) -> None:
    summary = report["summary"]
    if summary["total_cases"] != 16:
        raise ValueError("expected 16 predeclared cases")
    if summary["rank_mismatches"] != 0:
        raise ValueError("compatibility fallback rank mismatch")
    if summary["compatibility_svd_mismatches"] != 0:
        raise ValueError("compatibility fallback singular-value mismatch")
    if summary["robust_svd_mismatches"] != 0:
        raise ValueError("robust fallback singular-value mismatch")
    if summary["d3q19_compatibility_rank"] != 19:
        raise ValueError("D3Q19 compatibility rank changed")
    if summary["d3q19_robust_rank"] != 19:
        raise ValueError("D3Q19 robust rank changed")
    if not report["random_regression"]["passed"]:
        raise ValueError("ordinary-scale random regression failed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate()
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    try:
        validate_report(report)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
