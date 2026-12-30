"""Benchmark: 19x19 D3Q19 MRT matrix pure-torch fallback vs LAPACK.

Tests that ``inverse_f64`` and ``rank_f64`` produce results consistent with
LAPACK when LAPACK is explicitly disabled, using the actual D3Q19 MRT matrix
from ``tensorlbm.solver3d``.

Run standalone::

    python benchmarks/theme_siteadapt_1230_1432_24_t06_linalg_19x19.py \
        --output results.json

Exit code 0 = all checks passed; 1 = any check failed.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from tensorlbm.linalg_safe import (
    _inverse_f64_pure_torch,
    _rank_f64_pure_torch,
    inverse_f64,
    rank_f64,
)
from tensorlbm.solver3d import _M_D3Q19_DATA

# ---------------------------------------------------------------------------
# Thresholds (pre-declared, not tuned to results)
# ---------------------------------------------------------------------------
RELATIVE_FROBENIUS_TOL = 1e-12
TWO_SIDED_RESIDUAL_TOL = 1e-12
RANK_EXPECTED = 19

# ---------------------------------------------------------------------------
# LAPACK mocking
# ---------------------------------------------------------------------------


@contextmanager
def _disable_all_lapack() -> Iterator[None]:
    """Disable every LAPACK-backed entry point used by linalg_safe."""
    orig_torch_inv = torch.linalg.inv
    orig_torch_rank = torch.linalg.matrix_rank

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    torch.linalg.inv = unavailable
    torch.linalg.matrix_rank = unavailable
    try:
        yield
    finally:
        torch.linalg.inv = orig_torch_inv
        torch.linalg.matrix_rank = orig_torch_rank


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _relative_frobenius(a: np.ndarray, b: np.ndarray) -> float:
    """Relative Frobenius norm of (a - b) / ||b||_F."""
    diff = a - b
    denom = np.linalg.norm(b, "fro")
    if denom == 0.0:
        return float(np.linalg.norm(diff, "fro"))
    return float(np.linalg.norm(diff, "fro") / denom)


def _two_sided_residual(matrix: np.ndarray, inverse: np.ndarray) -> float:
    """Max of ||A·A^-1 - I||_inf and ||A^-1·A - I||_inf."""
    r1 = float(np.max(np.abs(matrix @ inverse - np.eye(matrix.shape[0]))))
    r2 = float(np.max(np.abs(inverse @ matrix - np.eye(matrix.shape[0]))))
    return max(r1, r2)


# ---------------------------------------------------------------------------
# Audit functions
# ---------------------------------------------------------------------------


def audit_inverse_pure_torch() -> dict[str, object]:
    """Test inverse_f64 pure-torch fallback on 19x19 D3Q19 MRT matrix."""
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = np.linalg.inv(matrix)

    with _disable_all_lapack():
        actual = inverse_f64(matrix)

    rel_frob = _relative_frobenius(actual, reference)
    resid = _two_sided_residual(matrix, actual)

    return {
        "matrix_size": list(matrix.shape),
        "relative_frobenius_error": rel_frob,
        "two_sided_residual": resid,
        "rel_frob_pass": rel_frob <= RELATIVE_FROBENIUS_TOL,
        "residual_pass": resid <= TWO_SIDED_RESIDUAL_TOL,
    }


def audit_rank_pure_torch() -> dict[str, object]:
    """Test rank_f64 pure-torch fallback on 19x19 D3Q19 MRT matrix."""
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = int(torch.linalg.matrix_rank(torch.tensor(matrix, dtype=torch.float64)).item())

    with _disable_all_lapack():
        actual = rank_f64(matrix)

    return {
        "matrix_size": list(matrix.shape),
        "expected_rank": RANK_EXPECTED,
        "lapack_reference_rank": reference,
        "pure_torch_rank": actual,
        "rank_matches_expected": actual == RANK_EXPECTED,
        "rank_matches_lapack": actual == reference,
    }


def audit_direct_pure_torch_inverse() -> dict[str, object]:
    """Test _inverse_f64_pure_torch directly (no fallback path)."""
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = np.linalg.inv(matrix)
    actual = _inverse_f64_pure_torch(matrix)

    rel_frob = _relative_frobenius(actual, reference)
    resid = _two_sided_residual(matrix, actual)

    return {
        "relative_frobenius_error": rel_frob,
        "two_sided_residual": resid,
        "rel_frob_pass": rel_frob <= RELATIVE_FROBENIUS_TOL,
        "residual_pass": resid <= TWO_SIDED_RESIDUAL_TOL,
    }


def audit_direct_pure_torch_rank() -> dict[str, object]:
    """Test _rank_f64_pure_torch directly (no fallback path)."""
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = int(torch.linalg.matrix_rank(torch.tensor(matrix, dtype=torch.float64)).item())
    actual = _rank_f64_pure_torch(matrix)

    return {
        "expected_rank": RANK_EXPECTED,
        "lapack_reference_rank": reference,
        "pure_torch_rank": actual,
        "rank_matches_expected": actual == RANK_EXPECTED,
        "rank_matches_lapack": actual == reference,
    }


# ---------------------------------------------------------------------------
# Report building & validation
# ---------------------------------------------------------------------------


def build_report() -> dict[str, object]:
    inverse = audit_inverse_pure_torch()
    rank = audit_rank_pure_torch()
    direct_inv = audit_direct_pure_torch_inverse()
    direct_rank = audit_direct_pure_torch_rank()

    passed = all(
        [
            inverse["rel_frob_pass"],
            inverse["residual_pass"],
            rank["rank_matches_expected"],
            rank["rank_matches_lapack"],
            direct_inv["rel_frob_pass"],
            direct_inv["residual_pass"],
            direct_rank["rank_matches_expected"],
            direct_rank["rank_matches_lapack"],
        ]
    )

    return {
        "thresholds": {
            "relative_frobenius_error_max": RELATIVE_FROBENIUS_TOL,
            "two_sided_residual_max": TWO_SIDED_RESIDUAL_TOL,
            "expected_rank": RANK_EXPECTED,
        },
        "inverse_pure_torch": inverse,
        "rank_pure_torch": rank,
        "direct_inverse_pure_torch": direct_inv,
        "direct_rank_pure_torch": direct_rank,
        "passed": passed,
    }


def validate_report(report: dict[str, object]) -> None:
    """Raise ValueError if any threshold is violated or structure is wrong."""
    thresholds = report["thresholds"]
    inv = report["inverse_pure_torch"]
    rank = report["rank_pure_torch"]
    direct_inv = report["direct_inverse_pure_torch"]
    direct_rank = report["direct_rank_pure_torch"]

    if inv["relative_frobenius_error"] > thresholds["relative_frobenius_error_max"]:
        raise ValueError(
            f"inverse relative Frobenius error {inv['relative_frobenius_error']:.3e} "
            f"> {thresholds['relative_frobenius_error_max']:.1e}"
        )
    if inv["two_sided_residual"] > thresholds["two_sided_residual_max"]:
        raise ValueError(
            f"inverse two-sided residual {inv['two_sided_residual']:.3e} "
            f"> {thresholds['two_sided_residual_max']:.1e}"
        )
    if rank["pure_torch_rank"] != thresholds["expected_rank"]:
        raise ValueError(
            f"rank expected {thresholds['expected_rank']}, got {rank['pure_torch_rank']}"
        )
    if direct_inv["relative_frobenius_error"] > thresholds["relative_frobenius_error_max"]:
        raise ValueError(
            f"direct inverse relative Frobenius error {direct_inv['relative_frobenius_error']:.3e} "
            f"> {thresholds['relative_frobenius_error_max']:.1e}"
        )
    if direct_inv["two_sided_residual"] > thresholds["two_sided_residual_max"]:
        raise ValueError(
            f"direct inverse two-sided residual {direct_inv['two_sided_residual']:.3e} "
            f"> {thresholds['two_sided_residual_max']:.1e}"
        )
    if direct_rank["pure_torch_rank"] != thresholds["expected_rank"]:
        raise ValueError(
            f"direct rank expected {thresholds['expected_rank']}, got {direct_rank['pure_torch_rank']}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="T06 19x19 D3Q19 linalg fallback benchmark")
    parser.add_argument("--output", type=str, help="Output JSON path (default: stdout)")
    args = parser.parse_args()

    report = build_report()
    validate_report(report)

    output_str = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(output_str, encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(output_str)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
