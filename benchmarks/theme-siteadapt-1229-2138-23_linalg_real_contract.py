#!/usr/bin/env python3
"""Reproduce and verify the real-matrix input contract of ``linalg_safe``.

The baseline mode records the pre-fix behaviour by applying the historical
float64 cast before calling the public helpers.  The default mode exercises the
current helpers directly and can compare valid results against that baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from tensorlbm.linalg_safe import inverse_f64, rank_f64

SCHEMA = "tensorlbm.siteadapt.linalg-real-contract/v1"
INVALID_CASES: tuple[tuple[str, Any], ...] = (
    ("complex128_rank_counterexample", np.array([[1j, 0.0], [0.0, 0.0]])),
    ("complex64_inverse_counterexample", np.array([[1j]], dtype=np.complex64)),
    ("python_complex_list", [[1j, 0.0], [0.0, 1.0]]),
    ("python_complex_tuple", ((1.0 + 2.0j, 0.0), (0.0, 1.0))),
    ("object_complex", np.array([[1j, 0.0], [0.0, 1.0]], dtype=object)),
    ("object_numpy_complex", np.array([[np.complex128(1j)]], dtype=object)),
    ("complex_zero_imaginary", np.array([[1.0 + 0.0j]])),
    ("complex_nan_imaginary", np.array([[complex(1.0, float("nan"))]])),
    ("complex_infinite_imaginary", np.array([[complex(1.0, float("inf"))]])),
    ("complex_scalar", np.array(1j)),
    ("complex_empty", np.empty((0, 2), dtype=np.complex128)),
    ("complex_non_square", np.array([[1j, 0.0, 0.0], [0.0, 1.0, 0.0]])),
)

VALID_CASES: tuple[tuple[str, Any, int], ...] = (
    (
        "float64_dense",
        np.array([[4.0, 1.0, 0.5], [0.5, 3.0, 1.0], [1.0, 0.5, 2.0]]),
        3,
    ),
    ("float32_diagonal", np.diag(np.array([2.0, 3.0, 4.0], dtype=np.float32)), 3),
    ("int64_identity", np.eye(3, dtype=np.int64), 3),
    ("bool_identity", np.eye(3, dtype=bool), 3),
)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _valid_record(name: str, matrix: Any, expected_rank: int) -> dict[str, Any]:
    rank = int(rank_f64(matrix))
    inverse = np.asarray(inverse_f64(matrix), dtype=np.float64)
    array = np.asarray(matrix, dtype=np.float64)
    residual = float(np.max(np.abs(array @ inverse - np.eye(array.shape[0]))))
    if rank != expected_rank:
        raise AssertionError(f"{name}: rank {rank} != {expected_rank}")
    if residual > 1e-10:
        raise AssertionError(f"{name}: inverse residual {residual:.3e} > 1e-10")
    return {
        "name": name,
        "input_dtype": str(np.asarray(matrix).dtype),
        "rank": rank,
        "inverse": inverse.tolist(),
        "inverse_residual_max": residual,
    }


def _invalid_record(name: str, matrix: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"name": name, "input_dtype": str(np.asarray(matrix).dtype)}
    for helper_name, helper in (("rank_f64", rank_f64), ("inverse_f64", inverse_f64)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                value = helper(matrix)
            except Exception as exc:  # evidence records the exact public outcome
                outcome = {
                    "accepted": False,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
            else:
                outcome = {
                    "accepted": True,
                    "value": _json_value(value),
                }
        outcome["warnings"] = [type(item.message).__name__ for item in caught]
        record[helper_name] = outcome
    return record


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_report(baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    valid = [_valid_record(name, matrix, rank) for name, matrix, rank in VALID_CASES]
    invalid = [_invalid_record(name, matrix) for name, matrix in INVALID_CASES]
    rejected = sum(
        all(
            record[helper]["accepted"] is False
            and record[helper]["exception_type"] == "ValueError"
            and record[helper]["warnings"] == []
            for helper in ("rank_f64", "inverse_f64")
        )
        for record in invalid
    )
    warning_count = sum(
        len(record[helper]["warnings"])
        for record in invalid
        for helper in ("rank_f64", "inverse_f64")
    )
    baseline_matches: bool | None = None
    if baseline is not None:
        baseline_matches = valid == baseline["valid_cases"]
    passed = rejected == len(INVALID_CASES) and warning_count == 0
    if baseline_matches is False:
        passed = False
    return {
        "schema": SCHEMA,
        "summary": {
            "invalid_cases": len(INVALID_CASES),
            "invalid_cases_rejected_with_value_error_and_no_warning": rejected,
            "warning_count": warning_count,
            "valid_cases": len(valid),
            "valid_cases_bitwise_match_baseline": baseline_matches,
            "passed": passed,
        },
        "valid_cases": valid,
        "invalid_cases": invalid,
        "valid_cases_sha256": _canonical_digest(valid),
    }


def validate_report(report: dict[str, Any]) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    summary = report["summary"]
    if summary["invalid_cases"] != len(INVALID_CASES):
        raise ValueError("invalid-case accounting changed")
    if summary["valid_cases"] != len(VALID_CASES):
        raise ValueError("valid-case accounting changed")
    if summary["warning_count"] != 0:
        raise ValueError("complex-input warnings remain")
    if summary["invalid_cases_rejected_with_value_error_and_no_warning"] != len(
        INVALID_CASES
    ):
        raise ValueError("not all complex inputs failed closed")
    if summary["valid_cases_bitwise_match_baseline"] is False:
        raise ValueError("valid real-input results changed")
    if report["valid_cases_sha256"] != _canonical_digest(report["valid_cases"]):
        raise ValueError("valid-case digest mismatch")
    if summary["passed"] is not True:
        raise ValueError("overall pass flag is not true")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--legacy-baseline",
        action="store_true",
        help="reproduce the historical float64-cast behaviour before validation",
    )
    args = parser.parse_args(argv)
    baseline = None
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    if args.legacy_baseline:
        global rank_f64, inverse_f64
        current_rank, current_inverse = rank_f64, inverse_f64

        def legacy_rank(matrix: Any) -> int:
            return current_rank(np.asarray(matrix, dtype=np.float64))

        def legacy_inverse(matrix: Any) -> np.ndarray:
            return current_inverse(np.asarray(matrix, dtype=np.float64))

        rank_f64, inverse_f64 = legacy_rank, legacy_inverse
    report = build_report(baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "invalid_cases": report["summary"]["invalid_cases"],
                "rejected": report["summary"][
                    "invalid_cases_rejected_with_value_error_and_no_warning"
                ],
                "warning_count": report["summary"]["warning_count"],
                "valid_cases_bitwise_match_baseline": report["summary"][
                    "valid_cases_bitwise_match_baseline"
                ],
                "passed": report["summary"]["passed"],
            },
            sort_keys=True,
        )
    )
    if args.legacy_baseline:
        return 2
    validate_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
