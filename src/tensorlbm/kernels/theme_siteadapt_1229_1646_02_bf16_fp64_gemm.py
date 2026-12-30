"""Portable CPU BF16 matrix multiplication with FP64 accumulation.

The public helpers in this module deliberately avoid native instruction-set
extensions.  FP64 sources are quantized directly to BF16 with round-half-even
bit arithmetic, avoiding the historical double rounding through FP32.  BF16
operands are converted exactly to FP64 and multiplied in bounded K-chunks, so
the result container and every accumulation step are FP64.  This is a
numerical reference path, not a performance fast path.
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


def _fp64_to_bf16_rne(value: torch.Tensor) -> torch.Tensor:
    """Convert finite FP64 values to BF16 with one exact RNE rounding.

    The conversion is performed on the FP64 sign/exponent/mantissa bits.  In
    particular, it does not pass through FP32, so values immediately below a
    BF16 midpoint cannot be lifted onto that midpoint by a second rounding.
    The caller is responsible for the dtype/device/finite preconditions.
    """

    shape = value.shape
    flat = value.contiguous().reshape(-1)
    raw = flat.view(torch.int64)
    sign = (raw >> 63) & 1
    exponent = (raw >> 52) & 0x7FF
    mantissa = raw & ((1 << 52) - 1)
    is_normal = exponent != 0
    significand = torch.where(is_normal, mantissa + (1 << 52), mantissa)

    # Normal BF16 results retain eight significand bits.  The low 45 FP64
    # mantissa bits are discarded with ties-to-even.
    shift = 45
    retained = significand >> shift
    remainder = significand & ((1 << shift) - 1)
    halfway = 1 << (shift - 1)
    round_up = (remainder > halfway) | ((remainder == halfway) & ((retained & 1) == 1))
    retained = retained + round_up.to(torch.int64)
    binary_exponent = exponent - 1023
    carry = retained >= 256
    retained = torch.where(carry, retained >> 1, retained)
    binary_exponent = torch.where(carry, binary_exponent + 1, binary_exponent)
    normal_bits = (sign << 15) | ((binary_exponent + 127) << 7) | (retained - 128)
    normal_bits = torch.where(
        binary_exponent > 127, (sign << 15) | 0x7F80, normal_bits
    )

    # Subnormal BF16 results are integer multiples of 2**-133.  FP64
    # subnormals and all smaller values round to signed zero.  Clamping the
    # shift keeps unused normal-range arithmetic well-defined.
    sub_shift = 942 - exponent
    clamped_shift = torch.clamp(sub_shift, min=1, max=62)
    sub_retained = significand >> clamped_shift
    sub_remainder = significand & ((1 << clamped_shift) - 1)
    sub_halfway = 1 << (clamped_shift - 1)
    sub_round_up = (sub_remainder > sub_halfway) | (
        (sub_remainder == sub_halfway) & ((sub_retained & 1) == 1)
    )
    sub_retained = sub_retained + sub_round_up.to(torch.int64)
    sub_retained = torch.where(sub_shift >= 63, torch.zeros_like(sub_retained), sub_retained)
    subnormal_bits = (sign << 15) | sub_retained

    normal_target = is_normal & (exponent >= 897)
    bits = torch.where(normal_target, normal_bits, subnormal_bits)
    return bits.to(torch.int16).view(torch.bfloat16).reshape(shape)


class _QuantizeBF16RNE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        ctx.input_dtype = value.dtype
        if value.dtype == torch.float32:
            return value.to(torch.bfloat16)
        return _fp64_to_bf16_rne(value)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.to(ctx.input_dtype)


def _quantize_bf16_rne(value: torch.Tensor) -> torch.Tensor:
    """Quantize FP32/FP64 with the same straight-through gradient as ``to``."""

    return _QuantizeBF16RNE.apply(value)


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
    return bf16_mm_fp64(
        _quantize_bf16_rne(A), _quantize_bf16_rne(X), k_chunk=k_chunk
    )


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
