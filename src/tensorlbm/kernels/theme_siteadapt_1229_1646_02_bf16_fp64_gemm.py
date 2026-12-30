"""Portable CPU BF16 matrix multiplication with FP64 accumulation.

The public helpers in this module deliberately avoid native instruction-set
extensions.  BF16 operands are converted exactly to FP64 and multiplied in
bounded K-chunks, so the result container and every accumulation step are
FP64.  This is a numerical reference path, not a performance fast path.
"""

from __future__ import annotations

import math

import torch

FP64_REL_TOL = 1e-12
BF16_FORWARD_REL_TOL = 1e-2


def _validate_bf16_matrix(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype != torch.bfloat16:
        raise TypeError(f"{name} must have dtype torch.bfloat16")
    if value.device.type != "cpu":
        raise ValueError(f"{name} must be on the CPU")
    if value.layout != torch.strided or value.ndim != 2:
        raise ValueError(f"{name} must be a strided 2-D matrix")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_chunk(k_chunk: int) -> None:
    if isinstance(k_chunk, bool) or not isinstance(k_chunk, int) or k_chunk < 1:
        raise ValueError("k_chunk must be a positive integer")


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively detect dtype views and shifted views of one storage."""

    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _validate_pair(A: torch.Tensor, X: torch.Tensor, k_chunk: int) -> tuple[int, int, int]:
    _validate_bf16_matrix(A, "A")
    _validate_bf16_matrix(X, "X")
    _validate_chunk(k_chunk)
    M, K = A.shape
    K2, N = X.shape
    if K != K2:
        raise ValueError(f"incompatible inner dimensions: {K} != {K2}")
    if M < 1 or K < 1 or N < 1:
        raise ValueError("all matrix dimensions must be positive")
    return M, K, N


def bf16_mm_fp64(
    A: torch.Tensor,
    X: torch.Tensor,
    *,
    k_chunk: int = 128,
) -> torch.Tensor:
    """Return ``A @ X`` as FP64 using FP64 products and FP64 accumulation.

    ``A`` and ``X`` must be finite CPU BF16 matrices.  ``k_chunk`` bounds the
    converted inner-dimension tiles.  Non-contiguous inputs are accepted.
    """

    M, K, N = _validate_pair(A, X, k_chunk)
    out = torch.zeros((M, N), dtype=torch.float64, device="cpu")
    for start in range(0, K, k_chunk):
        stop = min(start + k_chunk, K)
        left = A[:, start:stop].to(dtype=torch.float64)
        right = X[start:stop, :].to(dtype=torch.float64)
        out.add_(torch.mm(left, right))
    return out


def bf16_mm_fp64_out(
    A: torch.Tensor,
    X: torch.Tensor,
    out: torch.Tensor,
    *,
    k_chunk: int = 128,
) -> torch.Tensor:
    """Write ``A @ X`` into a contiguous CPU FP64 ``out`` and return it."""

    M, K, N = _validate_pair(A, X, k_chunk)
    if not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    if out.dtype != torch.float64:
        raise TypeError("out must have dtype torch.float64")
    if out.device.type != "cpu":
        raise ValueError("out must be on the CPU")
    if out.layout != torch.strided or out.shape != (M, N):
        raise ValueError(f"out must be a strided matrix with shape {(M, N)}")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    if _shares_storage(A, out) or _shares_storage(X, out):
        raise ValueError("out must not share storage with A or X")
    out.zero_()
    for start in range(0, K, k_chunk):
        stop = min(start + k_chunk, K)
        left = A[:, start:stop].to(dtype=torch.float64)
        right = X[start:stop, :].to(dtype=torch.float64)
        out.add_(torch.mm(left, right))
    return out


def bf16_forward_fp64_mm(
    A: torch.Tensor,
    X: torch.Tensor,
    *,
    k_chunk: int = 128,
) -> torch.Tensor:
    """Quantize FP32/FP64 inputs to BF16, then multiply with FP64 accumulation."""

    for value, name in ((A, "A"), (X, "X")):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"{name} must have dtype torch.float32 or torch.float64")
        if value.device.type != "cpu":
            raise ValueError(f"{name} must be on the CPU")
        if value.layout != torch.strided or value.ndim != 2:
            raise ValueError(f"{name} must be a strided 2-D matrix")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain only finite values")
    return bf16_mm_fp64(A.to(torch.bfloat16), X.to(torch.bfloat16), k_chunk=k_chunk)


def relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    """Scale-normalized maximum absolute error used by the equivalence gate."""

    if got.shape != ref.shape:
        raise ValueError("got and ref must have the same shape")
    got64 = got.to(dtype=torch.float64)
    ref64 = ref.to(dtype=torch.float64)
    if not bool(torch.isfinite(got64).all()) or not bool(torch.isfinite(ref64).all()):
        raise ValueError("got and ref must contain only finite values")
    denominator = ref64.abs().max().clamp_min(1e-300)
    return float((got64 - ref64).abs().max() / denominator)


def fsum_reference(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Independent scalar reference using :func:`math.fsum` for every output."""

    _validate_bf16_matrix(A, "A")
    _validate_bf16_matrix(X, "X")
    M, K = A.shape
    K2, N = X.shape
    if K != K2:
        raise ValueError(f"incompatible inner dimensions: {K} != {K2}")
    if M < 1 or K < 1 or N < 1:
        raise ValueError("all matrix dimensions must be positive")
    left = A.tolist()
    right = X.tolist()
    rows: list[list[float]] = []
    for i in range(M):
        row: list[float] = []
        for j in range(N):
            row.append(math.fsum(left[i][k] * right[k][j] for k in range(K)))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float64, device="cpu")
