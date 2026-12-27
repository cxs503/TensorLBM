"""Equivalence and fallback tests for the small-K GEMM kernel (``tensorlbm.kernels.small_k_gemm``).

Without a compiler (or with ``TENSORLBM_SMALL_K_GEMM=0``) the kernel tests skip and the fallback
contract is asserted instead: ``small_k_mm`` returns ``None``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tensorlbm import gemm_step
from tensorlbm.kernels import small_k_gemm as sk

_LIB = sk.library()
requires_kernel = pytest.mark.skipif(
    _LIB is None, reason="small-K kernel unavailable: " + (sk.last_error() or "unknown")
)

KS = [4, 6, 19, 27, 29]
RS = [4, 19, 27, 32]
NS = [1, 7, 1000, 65536]


def _rel(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def test_fallback_contract() -> None:
    """Unsupported calls return ``None``; a disabled kernel returns ``None`` for everything."""
    A = torch.randn(4, 19, dtype=torch.float64)
    X = torch.randn(19, 1000, dtype=torch.float64)
    assert sk.small_k_mm(torch.randn(64, 19), torch.randn(19, 8)) is None  # R > 32
    assert sk.small_k_mm(torch.randn(4, 33), torch.randn(33, 8)) is None  # K > 32
    assert sk.small_k_mm(torch.randn(4, 19), torch.randn(18, 8)) is None  # K mismatch
    assert (
        sk.small_k_mm(
            torch.randn(4, 19, dtype=torch.float16), torch.randn(19, 8, dtype=torch.float16)
        )
        is None
    )
    assert sk.small_k_mm(torch.randn(4, 19, 3), torch.randn(19, 8)) is None  # not a matrix
    if _LIB is None:
        assert sk.small_k_mm(A, X) is None
    else:
        assert sk.small_k_mm(A, X) is not None


def test_disabled_kernel_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SMALL_K_GEMM", "0")
    assert sk.library() is None
    assert sk.small_k_mm(torch.randn(4, 19), torch.randn(19, 64)) is None


@requires_kernel
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("N", NS)
@pytest.mark.parametrize("R", RS)
@pytest.mark.parametrize("K", KS)
def test_matches_torch_matmul(R: int, K: int, N: int, dtype: torch.dtype) -> None:
    torch.manual_seed(1000 * R + 31 * K + N)
    A = torch.randn(R, K, dtype=dtype)
    X = torch.randn(K, N, dtype=dtype)
    out = sk.small_k_mm(A, X)
    assert out is not None
    ref = torch.matmul(A, X)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert _rel(out, ref) <= (1e-13 if dtype == torch.float64 else 2e-6)


@requires_kernel
def test_non_contiguous_inputs_are_handled() -> None:
    torch.manual_seed(7)
    M = torch.randn(19, 29, dtype=torch.float64)
    X = torch.randn(29, 64, 7, dtype=torch.float64)[:, :, 3]
    A, X = M[:, 23:], X[23:]  # (19 x 6) column slice of M, (6 x 64) strided view
    assert not A.is_contiguous() and not X.is_contiguous()
    out = sk.small_k_mm(A, X)
    assert out is not None
    assert _rel(out, torch.matmul(A, X)) <= 1e-13


@requires_kernel
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_collision_with_and_without_kernel(split: bool, dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    f = (torch.rand(19, 4, 5, 6, dtype=dtype) + 1.0).requires_grad_()
    g = torch.randn_like(f)
    P, M = gemm_step.build_mats(0.8, np.float64 if dtype == torch.float64 else np.float32)
    P, M = torch.from_numpy(P).to(dtype), torch.from_numpy(M).to(dtype)
    ref = gemm_step.collide_gemm(f, P, M, split=split)
    (gref,) = torch.autograd.grad(ref, f, g)
    import os

    old = os.environ.get("TENSORLBM_GEMM_MM")
    os.environ["TENSORLBM_GEMM_MM"] = "smallk"
    try:
        out = gemm_step.collide_gemm(f, P, M, split=split)
        (gout,) = torch.autograd.grad(out, f, g)
    finally:
        if old is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = old
    tol = 1e-13 if dtype == torch.float64 else 2e-6
    assert _rel(out, ref) <= tol
    assert _rel(gout, gref) <= tol


@requires_kernel
def test_gradcheck_small() -> None:
    torch.manual_seed(3)
    A = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    X = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(sk.small_k_mm_autograd, (A, X))
    assert torch.autograd.gradgradcheck(sk.small_k_mm_autograd, (A, X))


@requires_kernel
@pytest.mark.parametrize("R,K,N", [(4, 19, 257), (19, 29, 1000), (19, 4, 33)])
def test_gradients_match_torch_matmul(R: int, K: int, N: int) -> None:
    torch.manual_seed(R * 100 + K)
    A = torch.randn(R, K, dtype=torch.float64, requires_grad=True)
    X = torch.randn(K, N, dtype=torch.float64, requires_grad=True)
    w = torch.randn(R, N, dtype=torch.float64)
    out = sk.small_k_mm_autograd(A, X)
    ref = torch.matmul(A, X)
    assert _rel(out, ref) <= 1e-13
    (gA, gX) = torch.autograd.grad(out, (A, X), w)
    (rA, rX) = torch.autograd.grad(ref, (A, X), w)
    assert _rel(gX, rX) <= 1e-13
    assert _rel(gA, rA) <= 1e-13


@requires_kernel
def test_grad_x_only_needs_a() -> None:
    """With a constant matrix the backward must not depend on X being kept alive."""
    torch.manual_seed(5)
    A = torch.randn(19, 29, dtype=torch.float64)
    X = torch.randn(29, 128, dtype=torch.float64, requires_grad=True)
    out = sk.small_k_mm_autograd(A, X)
    (gX,) = torch.autograd.grad(out, X, torch.ones_like(out))
    assert _rel(gX, A.t() @ torch.ones(19, 128, dtype=torch.float64)) <= 1e-13
