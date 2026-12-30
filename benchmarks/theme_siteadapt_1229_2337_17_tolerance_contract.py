"""Replayable evidence for the strict real-scalar tolerance contract.

The script records how ``inverse_f64`` and ``rank_f64`` handle predeclared
invalid and valid tolerance values.  ``--check`` enforces the repaired
contract; without it, the same raw observations can be captured from an older
revision for a before/after comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from tensorlbm.linalg_safe import inverse_f64, rank_f64

SCHEMA = "theme-siteadapt-1229-2337-17-tolerance-v1"
INVERSE_MATRIX = np.eye(2, dtype=np.float64)
RANK_MATRIX = np.diag(np.array([1.0, 0.5], dtype=np.float64))
RANK_TOL_MATRIX = np.diag(np.array([1.0, 1e-14, 0.0], dtype=np.float64))


class FloatLike:
    """Object accepted by ``float()`` but not by the public scalar contract."""

    def __float__(self) -> float:
        return 1e-10


INVALID_COMMON: tuple[tuple[str, Any], ...] = (
    ("python_true", True),
    ("python_false", False),
    ("numpy_true", np.bool_(True)),
    ("numpy_false", np.bool_(False)),
    ("numeric_string", "1e-10"),
    ("bytes", b"1e-10"),
    ("nan_string", "nan"),
    ("python_complex", complex(1e-10, 0.0)),
    ("numpy_complex", np.complex128(1e-10)),
    ("zero_dimensional_array", np.array(1e-10)),
    ("one_dimensional_array", np.array([1e-10])),
    ("torch_scalar_tensor", torch.tensor(1e-10)),
    ("list", [1e-10]),
    ("tuple", (1e-10,)),
    ("mapping", {"tol": 1e-10}),
    ("bare_object", object()),
    ("float_like_object", FloatLike()),
    ("decimal", Decimal("1e-10")),
    ("overflowing_integer", 10**1000),
    ("nan", float("nan")),
    ("positive_infinity", float("inf")),
    ("negative_infinity", -float("inf")),
    ("negative_value", -1.0),
)

INVALID_INVERSE_ONLY: tuple[tuple[str, Any], ...] = (
    ("zero", 0.0),
    ("none", None),
)

VALID_INVERSE: tuple[tuple[str, Any], ...] = (
    ("python_float", 1e-10),
    ("python_integer", 1),
    ("numpy_float64", np.float64(1e-10)),
    ("numpy_float32", np.float32(1e-10)),
    ("numpy_integer", np.int64(1)),
    ("fraction", Fraction(1, 10**10)),
)

VALID_RANK: tuple[tuple[str, Any, int], ...] = (
    ("none", None, 2),
    ("python_zero_float", 0.0, 2),
    ("python_zero_integer", 0, 2),
    ("python_float", 1e-12, 1),
    ("numpy_float64", np.float64(1e-12), 1),
    ("numpy_float32", np.float32(1e-12), 1),
    ("numpy_integer", np.int64(0), 2),
    ("fraction_zero", Fraction(0, 1), 2),
)


def _label(value: Any) -> str:
    return type(value).__name__


def _observe(call) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = call()
        except Exception as exc:  # noqa: BLE001 - evidence records the public outcome
            return {
                "outcome": "REJECTED_VALUEERROR" if isinstance(exc, ValueError) else "REJECTED_OTHER",
                "exception_type": type(exc).__name__,
                "message": str(exc).splitlines()[0][:300],
                "warning_count": len(caught),
            }
        return {
            "outcome": "ACCEPTED",
            "value": value.tolist() if isinstance(value, np.ndarray) else value,
            "warning_count": len(caught),
        }


def run_invalid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for api_name, function, matrix, extra in (
        ("inverse_f64", inverse_f64, INVERSE_MATRIX, INVALID_INVERSE_ONLY),
        ("rank_f64", rank_f64, RANK_MATRIX, ()),
    ):
        for case_name, value in INVALID_COMMON + extra:
            observation = _observe(lambda function=function, matrix=matrix, value=value: function(matrix, tol=value))
            rows.append(
                {
                    "api": api_name,
                    "case": case_name,
                    "value_type": _label(value),
                    **observation,
                }
            )
    return rows


def run_valid_cases() -> dict[str, Any]:
    inverse_reference = inverse_f64(INVERSE_MATRIX)
    inverse_rows = []
    for case_name, value in VALID_INVERSE:
        actual = inverse_f64(INVERSE_MATRIX, tol=value)
        inverse_rows.append(
            {
                "case": case_name,
                "value_type": _label(value),
                "bitwise_equal": bool(np.array_equal(actual, inverse_reference)),
            }
        )

    rank_rows = []
    for case_name, value, expected in VALID_RANK:
        actual = rank_f64(RANK_TOL_MATRIX, tol=value)
        rank_rows.append(
            {
                "case": case_name,
                "value_type": _label(value),
                "expected": expected,
                "actual": actual,
                "passed": actual == expected,
            }
        )
    return {
        "inverse": {"count": len(inverse_rows), "rows": inverse_rows},
        "rank": {"count": len(rank_rows), "rows": rank_rows},
    }


@contextmanager
def _without_lapack() -> Iterator[None]:
    originals = (
        (torch.linalg, "inv", torch.linalg.inv),
        (torch.linalg, "matrix_rank", torch.linalg.matrix_rank),
        (np.linalg, "inv", np.linalg.inv),
    )

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("LAPACK unavailable")

    try:
        for module, attribute, _original in originals:
            setattr(module, attribute, unavailable)
        yield
    finally:
        for module, attribute, original in reversed(originals):
            setattr(module, attribute, original)


def run_no_lapack_cases() -> dict[str, Any]:
    inverse_reference = inverse_f64(INVERSE_MATRIX, tol=1e-10)
    rank_reference = rank_f64(RANK_TOL_MATRIX, tol=1e-12)
    with _without_lapack():
        inverse_actual = inverse_f64(INVERSE_MATRIX, tol=np.float64(1e-10))
        rank_actual = rank_f64(RANK_TOL_MATRIX, tol=np.float64(1e-12))
    return {
        "inverse_bitwise_equal": bool(np.array_equal(inverse_actual, inverse_reference)),
        "rank_equal": rank_actual == rank_reference,
        "rank": rank_actual,
    }


def _garbage_inverse_counterexample() -> dict[str, Any]:
    originals = ((torch.linalg, "inv", torch.linalg.inv), (np.linalg, "inv", np.linalg.inv))
    garbage = torch.eye(2, dtype=torch.float64) * 0.5

    def broken(*args: Any, **kwargs: Any) -> torch.Tensor:
        return garbage.clone()

    try:
        torch.linalg.inv = broken
        np.linalg.inv = lambda *args, **kwargs: garbage.numpy().copy()
        observation = _observe(lambda: inverse_f64(INVERSE_MATRIX, tol=True))
    finally:
        for module, attribute, original in reversed(originals):
            setattr(module, attribute, original)
    observation["residual_if_accepted"] = (
        float(np.max(np.abs(INVERSE_MATRIX @ garbage.numpy() - np.eye(2))))
        if observation["outcome"] == "ACCEPTED"
        else None
    )
    return observation


def _rank_false_pass_counterexample() -> dict[str, Any]:
    observation = _observe(lambda: rank_f64(RANK_MATRIX, tol=True))
    observation["expected_rank"] = 2
    return observation


def build_report() -> dict[str, Any]:
    invalid = run_invalid_cases()
    valid = run_valid_cases()
    no_lapack = run_no_lapack_cases()
    garbage_inverse = _garbage_inverse_counterexample()
    rank_false_pass = _rank_false_pass_counterexample()

    invalid_rejected = sum(row["outcome"] == "REJECTED_VALUEERROR" for row in invalid)
    invalid_clean = sum(
        row["outcome"] == "REJECTED_VALUEERROR" and row["warning_count"] == 0 for row in invalid
    )
    valid_inverse_ok = all(row["bitwise_equal"] for row in valid["inverse"]["rows"])
    valid_rank_ok = all(row["passed"] for row in valid["rank"]["rows"])
    counterexamples_blocked = (
        garbage_inverse["outcome"] == "REJECTED_VALUEERROR"
        and rank_false_pass["outcome"] == "REJECTED_VALUEERROR"
    )
    passed = bool(
        invalid_rejected == len(invalid)
        and invalid_clean == len(invalid)
        and valid_inverse_ok
        and valid_rank_ok
        and no_lapack["inverse_bitwise_equal"]
        and no_lapack["rank_equal"]
        and counterexamples_blocked
    )
    return {
        "schema": SCHEMA,
        "summary": {
            "invalid_cases": len(invalid),
            "invalid_rejected_with_value_error": invalid_rejected,
            "invalid_rejected_without_warnings": invalid_clean,
            "valid_inverse_cases": valid["inverse"]["count"],
            "valid_inverse_bitwise_equal": valid_inverse_ok,
            "valid_rank_cases": valid["rank"]["count"],
            "valid_rank_passed": valid_rank_ok,
            "no_lapack_passed": no_lapack["inverse_bitwise_equal"] and no_lapack["rank_equal"],
            "counterexamples_blocked": counterexamples_blocked,
            "passed": passed,
        },
        "invalid": invalid,
        "valid": valid,
        "no_lapack": no_lapack,
        "counterexamples": {
            "garbage_inverse_with_boolean_tolerance": garbage_inverse,
            "rank_false_pass_with_boolean_tolerance": rank_false_pass,
        },
    }


def validate_report(report: dict[str, Any]) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    invalid = report.get("invalid")
    if not isinstance(invalid, list) or not invalid:
        raise ValueError("invalid cases must be a non-empty list")
    if summary.get("invalid_cases") != len(invalid):
        raise ValueError("invalid case count is inconsistent")
    for row in invalid:
        if row.get("outcome") != "REJECTED_VALUEERROR" or row.get("warning_count") != 0:
            raise ValueError("invalid tolerance was not rejected cleanly")
    if summary.get("invalid_rejected_with_value_error") != len(invalid):
        raise ValueError("invalid rejection count is inconsistent")
    if summary.get("invalid_rejected_without_warnings") != len(invalid):
        raise ValueError("warning-free rejection count is inconsistent")

    valid = report.get("valid")
    if not isinstance(valid, dict):
        raise ValueError("valid section must be an object")
    for api in ("inverse", "rank"):
        block = valid.get(api)
        if not isinstance(block, dict) or not isinstance(block.get("rows"), list):
            raise ValueError(f"valid.{api} must contain rows")
        if block.get("count") != len(block["rows"]):
            raise ValueError(f"valid.{api} count is inconsistent")
    if not all(row.get("bitwise_equal") is True for row in valid["inverse"]["rows"]):
        raise ValueError("valid inverse result changed")
    if not all(row.get("passed") is True for row in valid["rank"]["rows"]):
        raise ValueError("valid rank result changed")

    no_lapack = report.get("no_lapack")
    if not isinstance(no_lapack, dict) or not (
        no_lapack.get("inverse_bitwise_equal") is True and no_lapack.get("rank_equal") is True
    ):
        raise ValueError("no-LAPACK control failed")
    counterexamples = report.get("counterexamples")
    if not isinstance(counterexamples, dict):
        raise ValueError("counterexamples must be an object")
    for name in ("garbage_inverse_with_boolean_tolerance", "rank_false_pass_with_boolean_tolerance"):
        if counterexamples.get(name, {}).get("outcome") != "REJECTED_VALUEERROR":
            raise ValueError(f"counterexample was not blocked: {name}")
    if summary.get("passed") is not True:
        raise ValueError("overall passed flag is not true")
    if not math.isfinite(float(summary.get("invalid_cases", -1))):
        raise ValueError("invalid case count must be finite")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="fail unless the repaired contract passes")
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.check:
        validate_report(report)
    print(json.dumps(report["summary"], sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
