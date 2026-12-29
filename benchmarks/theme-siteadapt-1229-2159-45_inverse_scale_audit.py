"""Reproduce and guard scale-sensitive inverse verification.

The public inverse helper must accept well-conditioned matrices whose rows and
columns have very different scales.  It must also continue to reject singular
matrices.  This audit compares both the LAPACK path and the pure-torch fallback
against an independent torch inverse on a fixed, deterministic family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch

from tensorlbm.linalg_safe import (
    _inverse_f64_pure_torch,
    _residual,
    inverse_f64,
)

SCHEMA = "tensorlbm.inverse_scale_audit/v1"
SEED = 126
SCALED_CASES = 100
SINGULAR_CASES = 200
RELATIVE_TOLERANCE = 1e-12
RESIDUAL_TOLERANCE = 1e-10
SCALE_EXPONENT_RANGE = (-12, 12)
FIXED_SINGULAR = np.array(
    [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 0.0]],
    dtype=np.float64,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scaled_case(rng: np.random.Generator) -> np.ndarray:
    size = int(rng.integers(2, 9))
    base = rng.normal(size=(size, size))
    base += np.eye(size) * rng.uniform(0.5, 2.0)
    low, high = SCALE_EXPONENT_RANGE
    row_scale = 10.0 ** rng.uniform(low, high, size=size)
    column_scale = 10.0 ** rng.uniform(low, high, size=size)
    matrix = base * row_scale[:, None] * column_scale[None, :]
    if not np.all(np.isfinite(matrix)):
        raise RuntimeError("scaled case generation produced non-finite values")
    return matrix


def _singular_case(rng: np.random.Generator) -> np.ndarray:
    size = int(rng.integers(3, 9))
    matrix = rng.integers(-8, 9, size=(size, size)).astype(np.float64)
    matrix += np.eye(size) * 16.0
    row_scale = np.exp2(rng.uniform(-20.0, 20.0, size=size))
    column_scale = np.exp2(rng.uniform(-20.0, 20.0, size=size))
    matrix *= row_scale[:, None]
    matrix *= column_scale[None, :]
    # An exact duplicate row makes rank deficiency independent of roundoff in
    # the reference rank calculation.
    matrix[-1] = matrix[0]
    return matrix


def _reference_inverse(matrix: np.ndarray) -> np.ndarray:
    tensor = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    return torch.linalg.inv(tensor).cpu().numpy()


def _relative_frobenius_error(actual: np.ndarray, reference: np.ndarray) -> float:
    denominator = float(np.linalg.norm(reference))
    if denominator == 0.0:
        return float(np.linalg.norm(actual))
    return float(np.linalg.norm(actual - reference) / denominator)


def _evaluate_scaled(matrix: np.ndarray, *, fallback: bool) -> dict[str, object]:
    reference = _reference_inverse(matrix)
    try:
        actual = (
            _inverse_f64_pure_torch(matrix)
            if fallback
            else inverse_f64(matrix)
        )
    except Exception as exc:
        return {
            "accepted": False,
            "error_type": type(exc).__name__,
            "relative_frobenius_error": None,
            "equilibrated_residual": None,
        }
    return {
        "accepted": True,
        "error_type": None,
        "relative_frobenius_error": _relative_frobenius_error(actual, reference),
        "equilibrated_residual": _residual(matrix, actual),
    }


def _run_scaled_cases() -> dict[str, object]:
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, object]] = []
    for index in range(SCALED_CASES):
        matrix = _scaled_case(rng)
        rows.append(
            {
                "index": index,
                "lapack": _evaluate_scaled(matrix, fallback=False),
                "fallback": _evaluate_scaled(matrix, fallback=True),
            }
        )

    def summarize(path: str) -> dict[str, object]:
        selected = [row[path] for row in rows]
        accepted = sum(bool(row["accepted"]) for row in selected)
        relative_errors = [
            float(row["relative_frobenius_error"])
            for row in selected
            if row["relative_frobenius_error"] is not None
        ]
        residuals = [
            float(row["equilibrated_residual"])
            for row in selected
            if row["equilibrated_residual"] is not None
        ]
        return {
            "count": len(selected),
            "accepted": accepted,
            "rejected": len(selected) - accepted,
            "max_relative_frobenius_error": max(relative_errors, default=None),
            "max_equilibrated_residual": max(residuals, default=None),
            "failures": [
                {"index": row["index"], **row[path]}
                for row in rows
                if not bool(row[path]["accepted"])
                or float(row[path]["relative_frobenius_error"])
                > RELATIVE_TOLERANCE
                or float(row[path]["equilibrated_residual"])
                > RESIDUAL_TOLERANCE
            ],
        }

    return {
        "count": len(rows),
        "lapack": summarize("lapack"),
        "fallback": summarize("fallback"),
        "rows": rows,
    }


def _run_singular_cases() -> dict[str, object]:
    rng = np.random.default_rng(SEED + 1)
    public_rejected = 0
    fallback_rejected = 0
    accepted: list[dict[str, object]] = []
    for index in range(SINGULAR_CASES):
        matrix = _singular_case(rng)
        try:
            inverse_f64(matrix)
        except RuntimeError:
            public_rejected += 1
        else:
            accepted.append({"index": index, "path": "public"})

        try:
            candidate = _inverse_f64_pure_torch(matrix)
        except RuntimeError:
            fallback_rejected += 1
        else:
            if not np.isfinite(_residual(matrix, candidate)) or (
                _residual(matrix, candidate) > RESIDUAL_TOLERANCE
            ):
                fallback_rejected += 1
            else:
                accepted.append({"index": index, "path": "fallback"})

    return {
        "count": SINGULAR_CASES,
        "public_rejected": public_rejected,
        "fallback_rejected": fallback_rejected,
        "accepted": accepted,
    }


def build_report() -> dict[str, object]:
    scaled = _run_scaled_cases()
    singular = _run_singular_cases()
    try:
        inverse_f64(FIXED_SINGULAR)
    except RuntimeError:
        fixed_rejected = True
    else:
        fixed_rejected = False

    scaled_passed = all(
        scaled[path]["accepted"] == SCALED_CASES
        and scaled[path]["max_relative_frobenius_error"] <= RELATIVE_TOLERANCE
        and scaled[path]["max_equilibrated_residual"] <= RESIDUAL_TOLERANCE
        for path in ("lapack", "fallback")
    )
    singular_passed = (
        singular["public_rejected"] == SINGULAR_CASES
        and singular["fallback_rejected"] == SINGULAR_CASES
        and not singular["accepted"]
    )
    passed = bool(scaled_passed and singular_passed and fixed_rejected)
    return {
        "schema": SCHEMA,
        "source_sha256": _sha256(
            Path(__file__).resolve().parents[1] / "src" / "tensorlbm" / "linalg_safe.py"
        ),
        "audit_sha256": _sha256(Path(__file__).resolve()),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
        },
        "design": {
            "seed": SEED,
            "scaled_cases": SCALED_CASES,
            "singular_cases": SINGULAR_CASES,
            "relative_frobenius_tolerance": RELATIVE_TOLERANCE,
            "equilibrated_residual_tolerance": RESIDUAL_TOLERANCE,
            "scale_exponent_range": list(SCALE_EXPONENT_RANGE),
        },
        "scaled": scaled,
        "singular": singular,
        "fixed_singular": {
            "reference_rank": int(
                torch.linalg.matrix_rank(
                    torch.tensor(FIXED_SINGULAR, dtype=torch.float64)
                ).item()
            ),
            "public_rejected": fixed_rejected,
        },
        "summary": {
            "scaled_passed": scaled_passed,
            "singular_passed": singular_passed,
            "fixed_singular_passed": fixed_rejected,
            "passed": passed,
        },
    }


def validate_report(report: dict[str, object]) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    for key in ("source_sha256", "audit_sha256"):
        value = report.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"invalid {key}")
        int(value, 16)
    design = report.get("design")
    expected = {
        "seed": SEED,
        "scaled_cases": SCALED_CASES,
        "singular_cases": SINGULAR_CASES,
        "relative_frobenius_tolerance": RELATIVE_TOLERANCE,
        "equilibrated_residual_tolerance": RESIDUAL_TOLERANCE,
        "scale_exponent_range": list(SCALE_EXPONENT_RANGE),
    }
    if design != expected:
        raise ValueError("audit design changed")
    scaled = report["scaled"]
    singular = report["singular"]
    summary = report["summary"]
    if scaled["count"] != SCALED_CASES or len(scaled["rows"]) != SCALED_CASES:
        raise ValueError("scaled case inventory changed")
    if singular["count"] != SINGULAR_CASES:
        raise ValueError("singular case inventory changed")
    for path in ("lapack", "fallback"):
        row = scaled[path]
        if row["count"] != SCALED_CASES:
            raise ValueError("scaled path count changed")
        if row["accepted"] + row["rejected"] != SCALED_CASES:
            raise ValueError("scaled path accounting changed")
        if row["accepted"] != SCALED_CASES:
            raise ValueError("scaled matrices were not all accepted")
        for key, tolerance in (
            ("max_relative_frobenius_error", RELATIVE_TOLERANCE),
            ("max_equilibrated_residual", RESIDUAL_TOLERANCE),
        ):
            value = row[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"non-finite {key}")
            if value < 0.0 or value > tolerance:
                raise ValueError(f"{key} exceeds tolerance")
        if row["failures"]:
            raise ValueError("scaled failures must be empty")
    for case in scaled["rows"]:
        for path in ("lapack", "fallback"):
            result = case[path]
            if result["accepted"] is not True:
                raise ValueError("scaled row was not accepted")
            for key, tolerance in (
                ("relative_frobenius_error", RELATIVE_TOLERANCE),
                ("equilibrated_residual", RESIDUAL_TOLERANCE),
            ):
                value = result[key]
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"non-finite row {key}")
                if value < 0.0 or value > tolerance:
                    raise ValueError(f"row {key} exceeds tolerance")
    if singular["public_rejected"] != SINGULAR_CASES:
        raise ValueError("public inverse did not reject all singular matrices")
    if singular["fallback_rejected"] != SINGULAR_CASES:
        raise ValueError("fallback did not reject all singular matrices")
    if singular["accepted"]:
        raise ValueError("singular matrix was accepted")
    if report["fixed_singular"]["public_rejected"] is not True:
        raise ValueError("fixed singular matrix was accepted")
    if summary != {
        "scaled_passed": True,
        "singular_passed": True,
        "fixed_singular_passed": True,
        "passed": True,
    }:
        raise ValueError("report summary is not a full pass")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "passed": report["summary"]["passed"],
                "lapack_accepted": report["scaled"]["lapack"]["accepted"],
                "fallback_accepted": report["scaled"]["fallback"]["accepted"],
                "singular_rejected": report["singular"]["public_rejected"],
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )
    if args.check:
        validate_report(report)
        return 0 if report["summary"]["passed"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
