"""Consistency tests: pure-torch fallback vs LAPACK paths in linalg_safe.

These tests verify that the pure-torch Gaussian elimination inverse and
Jacobi-SVD rank implementations produce results numerically indistinguishable
from the LAPACK-backed paths (torch.linalg / np.linalg) for the D3Q19 MRT
matrix and a suite of random matrices spanning a wide condition-number range.

Scenario mapping: infra-for:suboff
Serves: SUBOFF 主锚 C_T 相对实验偏差 — MRT 碰撞的 19×19 矩阵求逆是核心
        数值内核，纯 torch 回退与 LAPACK 路径的一致性验证确保无 LAPACK
        轮子不引入偏差。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.linalg_safe import (
    _inverse_f64_pure_torch,
    _rank_f64_pure_torch,
    _residual,
    inverse_f64,
    rank_f64,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_RESULTS_FILE = (
    Path(__file__).resolve().parents[1] / "docs/evidence/theme-siteadapt-0101-0919-18/results.json"
)


def _symmetric_relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric relative error: max|a-b| / max(|a|,|b|,1).

    This avoids division-by-zero blow-up when both a and b are near zero.
    """
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)
    return float(np.max(np.abs(a - b)) / np.max(denom))


def _generate_random_matrix(
    n: int,
    cond_target: float,
    seed: int = 42,
) -> np.ndarray:
    """Generate an n×n matrix with approximately the given condition number.

    Uses A = U @ diag(s) @ V^T where s[0]/s[-1] ≈ cond_target.
    """
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0, math.log10(cond_target), n)
    return U @ np.diag(s) @ V


# ---------------------------------------------------------------------------
# D3Q19 MRT matrix tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mrt_matrix() -> np.ndarray:
    """Load the production D3Q19 MRT moment matrix."""
    from tensorlbm.solver3d import _build_d3q19_mrt_matrices

    M, _ = _build_d3q19_mrt_matrices()
    return np.array(M, dtype=np.float64)


def test_inverse_pure_torch_vs_lapack_mrt(mrt_matrix: np.ndarray) -> None:
    """Pure-torch inverse of the D3Q19 MRT matrix vs LAPACK paths.

    The MRT matrix is well-conditioned (cond≈45), so we expect
    element-wise agreement at machine precision.
    """
    pure = _inverse_f64_pure_torch(mrt_matrix)

    # LAPACK via torch
    torch_inv = torch.linalg.inv(torch.tensor(mrt_matrix, dtype=torch.float64)).numpy()
    # LAPACK via numpy
    np_inv = np.linalg.inv(mrt_matrix)

    # Use symmetric relative error to avoid near-zero denominator blow-up
    rel_torch = _symmetric_relative_error(pure, torch_inv)
    rel_np = _symmetric_relative_error(pure, np_inv)

    # Also check the identity residual (the true measure of inverse quality)
    residual_pure = _residual(mrt_matrix, pure)
    residual_torch = _residual(mrt_matrix, torch_inv)

    assert rel_torch < 1e-12, f"pure-torch vs torch.linalg.inv sym_rel_err={rel_torch:.3e} > 1e-12"
    assert rel_np < 1e-12, f"pure-torch vs np.linalg.inv sym_rel_err={rel_np:.3e} > 1e-12"
    assert residual_pure < 1e-10, f"pure-torch identity residual={residual_pure:.3e} > 1e-10"
    # LAPACK should be at least as good
    assert residual_torch <= residual_pure * 10, (
        f"LAPACK residual {residual_torch:.3e} unexpectedly worse than pure {residual_pure:.3e}"
    )


def test_inverse_f64_returns_lapack_path_for_mrt(mrt_matrix: np.ndarray) -> None:
    """inverse_f64 should pick the LAPACK path (not pure-torch) for well-conditioned MRT."""
    result = inverse_f64(mrt_matrix)
    # The LAPACK path should be used (residual < tol=1e-10)
    torch_inv = torch.linalg.inv(torch.tensor(mrt_matrix, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(result, torch_inv, rtol=1e-14, atol=0.0)


def test_rank_pure_torch_vs_lapack_mrt(mrt_matrix: np.ndarray) -> None:
    """Pure-torch rank of the D3Q19 MRT matrix vs LAPACK path."""
    pure_rank = _rank_f64_pure_torch(mrt_matrix)
    torch_rank = int(torch.linalg.matrix_rank(torch.tensor(mrt_matrix, dtype=torch.float64)).item())

    assert pure_rank == torch_rank, (
        f"pure-torch rank={pure_rank} != torch.linalg.matrix_rank={torch_rank}"
    )


def test_rank_f64_consistent_with_lapack_mrt(mrt_matrix: np.ndarray) -> None:
    """rank_f64 should return the same rank as torch.linalg.matrix_rank."""
    result = rank_f64(mrt_matrix)
    expected = int(torch.linalg.matrix_rank(torch.tensor(mrt_matrix, dtype=torch.float64)).item())
    assert result == expected, f"rank_f64={result} != expected={expected}"


# ---------------------------------------------------------------------------
# Random matrix suite (5 condition-number levels)
# ---------------------------------------------------------------------------

# (n, cond_target, seed) for each arm
_RANDOM_CASES = [
    (19, 1e2, 100),  # well-conditioned
    (19, 1e6, 101),  # moderate
    (19, 1e10, 102),  # ill-conditioned
    (19, 1e14, 103),  # very ill-conditioned
    (19, 1e16, 104),  # near-singular
]


@pytest.mark.parametrize("n,cond,seed", _RANDOM_CASES)
def test_inverse_pure_torch_vs_lapack_random(n: int, cond: float, seed: int) -> None:
    """Pure-torch inverse vs LAPACK for random matrices at various condition numbers.

    For well-conditioned matrices we demand element-wise agreement at 1e-12.
    For ill-conditioned matrices we check that the inverse is still valid
    (identity residual < threshold) and that the symmetric relative error is
    bounded by a condition-number-dependent threshold.

    Note: For cond >= 1e14, both pure-torch and LAPACK may produce inverses
    with large residuals due to floating-point limitations. The pure-torch
    Jacobi SVD rank detection can sometimes be MORE robust than LAPACK's
    default threshold for near-singular matrices.
    """
    matrix = _generate_random_matrix(n, cond, seed)
    pure = _inverse_f64_pure_torch(matrix)

    torch_inv = torch.linalg.inv(torch.tensor(matrix, dtype=torch.float64)).numpy()
    np_inv = np.linalg.inv(matrix)

    rel_torch = _symmetric_relative_error(pure, torch_inv)
    rel_np = _symmetric_relative_error(pure, np_inv)

    # Identity residual is the true measure of inverse quality
    residual_pure = _residual(matrix, pure)
    residual_torch = _residual(matrix, torch_inv)

    # Thresholds scale with condition number
    if cond >= 1e16:
        # Near-singular: both paths may have large residuals
        rel_threshold = 1e-2
        res_threshold = 1.0
    elif cond >= 1e14:
        # Very ill-conditioned: expect ~1e-3 residual
        rel_threshold = 1e-2
        res_threshold = 1e-2
    elif cond >= 1e10:
        # Ill-conditioned: expect ~1e-6 residual
        rel_threshold = 1e-4
        res_threshold = 1e-4
    elif cond >= 1e6:
        # Moderate: expect ~1e-8 residual
        rel_threshold = 1e-6
        res_threshold = 1e-6
    else:
        # Well-conditioned: expect ~1e-12 residual
        rel_threshold = 1e-12
        res_threshold = 1e-10

    assert rel_torch < rel_threshold, (
        f"cond={cond:.0e}: pure-torch vs torch.linalg.inv "
        f"sym_rel_err={rel_torch:.3e} > {rel_threshold:.1e}"
    )
    assert rel_np < rel_threshold, (
        f"cond={cond:.0e}: pure-torch vs np.linalg.inv "
        f"sym_rel_err={rel_np:.3e} > {rel_threshold:.1e}"
    )
    assert residual_pure < res_threshold, (
        f"cond={cond:.0e}: pure-torch identity residual={residual_pure:.3e} > {res_threshold:.1e} "
        f"(LAPACK residual={residual_torch:.3e})"
    )


@pytest.mark.parametrize("n,cond,seed", _RANDOM_CASES)
def test_rank_pure_torch_vs_lapack_random(n: int, cond: float, seed: int) -> None:
    """Pure-torch rank vs LAPACK for random matrices at various condition numbers."""
    matrix = _generate_random_matrix(n, cond, seed)
    pure_rank = _rank_f64_pure_torch(matrix)
    torch_rank = int(torch.linalg.matrix_rank(torch.tensor(matrix, dtype=torch.float64)).item())

    assert pure_rank == torch_rank, (
        f"cond={cond:.0e}: pure-torch rank={pure_rank} != torch.linalg.matrix_rank={torch_rank}"
    )


@pytest.mark.parametrize("n,cond,seed", _RANDOM_CASES)
def test_rank_f64_consistent_random(n: int, cond: float, seed: int) -> None:
    """rank_f64 should match torch.linalg.matrix_rank for random matrices."""
    matrix = _generate_random_matrix(n, cond, seed)
    result = rank_f64(matrix)
    expected = int(torch.linalg.matrix_rank(torch.tensor(matrix, dtype=torch.float64)).item())
    assert result == expected, f"cond={cond:.0e}: rank_f64={result} != expected={expected}"


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------


def test_inverse_pure_torch_identity_matrix() -> None:
    """Pure-torch inverse of identity should be identity."""
    identity = np.eye(19, dtype=np.float64)
    result = _inverse_f64_pure_torch(identity)
    np.testing.assert_allclose(result, identity, rtol=1e-14, atol=0.0)


def test_inverse_pure_torch_diagonal_matrix() -> None:
    """Pure-torch inverse of diagonal matrix should be element-wise reciprocal."""
    diag = np.diag(
        np.array(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
                15.0,
                16.0,
                17.0,
                18.0,
                19.0,
            ],
            dtype=np.float64,
        )
    )
    expected = np.diag(1.0 / np.diag(diag))
    result = _inverse_f64_pure_torch(diag)
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=0.0)


def test_rank_pure_torch_zero_matrix() -> None:
    """Pure-torch rank of zero matrix should be 0."""
    zero = np.zeros((19, 19), dtype=np.float64)
    assert _rank_f64_pure_torch(zero) == 0


def test_rank_pure_torch_full_rank() -> None:
    """Pure-torch rank of full-rank matrix should be n."""
    rng = np.random.default_rng(999)
    A = rng.standard_normal((19, 19))
    assert _rank_f64_pure_torch(A) == 19


# ---------------------------------------------------------------------------
# Results summary
# ---------------------------------------------------------------------------


def test_archived_results_are_readable_and_copyable(tmp_path: Path) -> None:
    """Keep the original evidence read-only while testing a local copy."""
    archived = _RESULTS_FILE.read_bytes()
    destination = tmp_path / "results.json"
    destination.write_bytes(archived)
    receipt = json.loads(destination.read_bytes())

    assert receipt["task_key"] == "theme-siteadapt-0101-0919-18"
    assert receipt["mission"] == "m37845"
    assert receipt["tests"]["mrt_inverse"]["rank_pure"] == 19
    assert receipt["tests"]["mrt_inverse"]["rank_torch"] == 19
    assert destination.read_bytes() == _RESULTS_FILE.read_bytes() == archived
