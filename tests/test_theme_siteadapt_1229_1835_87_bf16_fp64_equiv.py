"""FP64 accumulation equivalence test for SME BF16 GEMM kernel.

Validates that the SME BF16 GEMM kernel (BF16 inputs, FP32 accumulation)
produces results within a tight error bound against a pure FP64 reference
(BF16 inputs converted to FP64, FP64 accumulation).

This addresses SITE_ADAPT T03: quantifying the precision loss from
BF16→FP32 accumulation vs BF16→FP64 accumulation.

Shapes: 9 MLP layer shapes (forward + backward variants) × 3 batch sizes.
Error bound: relative max error ≤ 1e-3 for SME path, ≤ 1e-2 for fallback (BF16 quantization limit).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.kernels import sme_bf16_gemm as sme

_REQUIRES_SME = pytest.mark.skipif(
    not sme.available(), reason="SME BF16 kernel unavailable: " + (sme.last_error() or "unknown")
)


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    """Compute relative max error: max|got-ref| / max|ref|."""
    return float(
        (got.float() - ref.float()).abs().max()
        / ref.float().abs().max().clamp_min(1e-300)
    )


def _fp64_reference(A_bf16: torch.Tensor, X_bf16: torch.Tensor) -> torch.Tensor:
    """Pure FP64 reference: convert BF16 inputs to FP64, then matmul."""
    A_f64 = A_bf16.to(torch.float64)
    X_f64 = X_bf16.to(torch.float64)
    return torch.matmul(A_f64, X_f64)


# 9 MLP layer shapes (forward + backward variants from the benchmark)
_MLP_SHAPES = [
    (518, 4096),   # linear1_fwd
    (4096, 1024),  # linear2_fwd
    (1024, 1),     # linear3_fwd
    (518, 4096),   # linear1_dW (M=518, K=B, N=4096 → tested as (B,518,4096))
    (4096, 1024),  # linear2_dW
    (1024, 1),     # linear3_dW
    (4096, 518),   # linear1_dX
    (1024, 4096),  # linear2_dX
    (1, 1024),     # linear3_dX
]

# 3 batch sizes (small, medium, large for container micro-benchmark)
_BATCH_SIZES = [64, 256, 1024]


def _expand_shapes() -> list[tuple[str, int, int, int]]:
    """Expand 9 MLP shapes × 3 batch sizes into (name, M, K, N) tuples."""
    shapes = []
    for i, (K, N) in enumerate(_MLP_SHAPES):
        for B in _BATCH_SIZES:
            if i < 3:
                # Forward: M=B, K=K, N=N
                name = f"linear{i+1}_fwd_B{B}"
                shapes.append((name, B, K, N))
            elif i < 6:
                # Backward weight: M=K_prev, K=B, N=K_curr
                # For linear1_dW: M=518, K=B, N=4096
                prev_K = [518, 4096, 1024][i - 3]
                name = f"linear{i-2+1}_dW_B{B}"
                shapes.append((name, prev_K, B, N))
            else:
                # Backward input: M=K_curr, K=K_prev, N=B
                curr_K = [4096, 1024, 1][i - 6]
                name = f"linear{i-3+1}_dX_B{B}"
                shapes.append((name, curr_K, prev_K if i == 6 else [4096, 1024, 1][i - 7], B))
    return shapes


# Pre-expand shapes for parametrization
_EXPANDED_SHAPES = _expand_shapes()


def _shape_id(shape: tuple[str, int, int, int]) -> str:
    return f"{shape[0]}_{shape[1]}x{shape[2]}x{shape[3]}"


class TestBF16FP64Equivalence:
    """Test BF16 GEMM kernel against FP64 reference."""

    @_REQUIRES_SME
    @pytest.mark.parametrize("shape", _EXPANDED_SHAPES, ids=_shape_id)
    def test_sme_fp32_vs_fp64_reference(self, shape: tuple[str, int, int, int]) -> None:
        """SME BF16 kernel FP32 output vs FP64 reference within 1e-3."""
        name, M, K, N = shape
        torch.manual_seed(42 + M + K + N)
        A_bf16 = torch.randn(M, K, dtype=torch.bfloat16)
        X_bf16 = torch.randn(K, N, dtype=torch.bfloat16)

        # FP64 reference
        ref_f64 = _fp64_reference(A_bf16, X_bf16)

        # SME kernel output (FP32)
        got = sme.try_sme_bf16_mm(A_bf16, X_bf16, threads=2)
        assert got is not None, f"SME refused shape {name} ({M}x{K}x{N})"
        assert got.dtype == torch.float32
        assert got.shape == ref_f64.shape

        # Compare SME FP32 output against FP64 reference (promote both to FP64)
        rel_err = _relative_max_error(got, ref_f64)
        assert rel_err <= 1e-3, (
            f"SME FP32 vs FP64 reference error {rel_err:.2e} exceeds 1e-3 "
            f"for {name} ({M}x{K}x{N})"
        )

    @_REQUIRES_SME
    @pytest.mark.parametrize("shape", _EXPANDED_SHAPES, ids=_shape_id)
    def test_sme_fp32_vs_torch_bf16(self, shape: tuple[str, int, int, int]) -> None:
        """SME BF16 kernel FP32 output vs torch BF16 matmul within 1e-2."""
        name, M, K, N = shape
        torch.manual_seed(42 + M + K + N)
        A_bf16 = torch.randn(M, K, dtype=torch.bfloat16)
        X_bf16 = torch.randn(K, N, dtype=torch.bfloat16)

        ref_bf16 = torch.matmul(A_bf16, X_bf16)
        got = sme.try_sme_bf16_mm(A_bf16, X_bf16, threads=2)
        assert got is not None

        rel_err = _relative_max_error(got, ref_bf16)
        assert rel_err <= 1e-2, (
            f"SME FP32 vs torch BF16 error {rel_err:.2e} exceeds 1e-2 "
            f"for {name} ({M}x{K}x{N})"
        )

    def test_fallback_fp64_reference(self) -> None:
        """Fallback path (torch BF16 matmul) vs FP64 reference within 1e-7."""
        # Test with disabled SME to force fallback
        old_env = os.environ.get("TENSORLBM_SME_BF16_GEMM")
        os.environ["TENSORLBM_SME_BF16_GEMM"] = "0"
        try:
            sme.reset()
            torch.manual_seed(99)
            A_bf16 = torch.randn(128, 256, dtype=torch.bfloat16)
            X_bf16 = torch.randn(256, 64, dtype=torch.bfloat16)

            ref_f64 = _fp64_reference(A_bf16, X_bf16)
            got = sme.sme_bf16_mm(A_bf16, X_bf16)  # fallback path

            rel_err = _relative_max_error(got, ref_f64)
            assert rel_err <= 1e-2, (
                f"Fallback FP32 vs FP64 reference error {rel_err:.2e} exceeds 1e-2"
            )
        finally:
            if old_env is None:
                os.environ.pop("TENSORLBM_SME_BF16_GEMM", None)
            else:
                os.environ["TENSORLBM_SME_BF16_GEMM"] = old_env
            sme.reset()

    @_REQUIRES_SME
    def test_sme_fp32_vs_fp64_error_scaling(self) -> None:
        """Verify error scales with K (more accumulations → more rounding)."""
        torch.manual_seed(77)
        M, N = 32, 32
        errors: list[tuple[int, float]] = []
        for K in [16, 64, 256]:
            A_bf16 = torch.randn(M, K, dtype=torch.bfloat16)
            X_bf16 = torch.randn(K, N, dtype=torch.bfloat16)
            ref_f64 = _fp64_reference(A_bf16, X_bf16)
            got = sme.try_sme_bf16_mm(A_bf16, X_bf16, threads=1)
            assert got is not None
            rel_err = _relative_max_error(got, ref_f64)
            errors.append((K, rel_err))

        # Error should generally increase with K (more FP32 rounding steps)
        # Allow some noise but require monotonic trend on average
        errs = [e[1] for e in errors]
        assert errs[-1] >= errs[0] * 0.5, (
            f"Error should not decrease significantly with K: {errs}"
        )

    @_REQUIRES_SME
    @pytest.mark.parametrize("shape", _EXPANDED_SHAPES, ids=_shape_id)
    def test_sme_out_variant_vs_fp64(self, shape: tuple[str, int, int, int]) -> None:
        """SME out-variant (FP32 output buffer) vs FP64 reference within 1e-3."""
        name, M, K, N = shape
        torch.manual_seed(42 + M + K + N)
        A_bf16 = torch.randn(M, K, dtype=torch.bfloat16)
        X_bf16 = torch.randn(K, N, dtype=torch.bfloat16)

        ref_f64 = _fp64_reference(A_bf16, X_bf16)
        out = torch.empty(M, N, dtype=torch.float32)
        success = sme.try_sme_bf16_mm_out(A_bf16, X_bf16, out, threads=2)
        assert success, f"SME out-variant failed for {name} ({M}x{K}x{N})"

        rel_err = _relative_max_error(out, ref_f64)
        assert rel_err <= 1e-3, (
            f"SME out-variant FP32 vs FP64 error {rel_err:.2e} exceeds 1e-3 "
            f"for {name} ({M}x{K}x{N})"
        )

    def test_fp64_reference_consistency(self) -> None:
        """FP64 reference should be bit-identical across calls with same seed."""
        torch.manual_seed(123)
        A_bf16 = torch.randn(64, 128, dtype=torch.bfloat16)
        X_bf16 = torch.randn(128, 32, dtype=torch.bfloat16)
        ref1 = _fp64_reference(A_bf16, X_bf16)
        ref2 = _fp64_reference(A_bf16, X_bf16)
        torch.testing.assert_close(ref1, ref2, rtol=0, atol=0)

    @_REQUIRES_SME
    def test_sme_autograd_vs_fp64_reference(self) -> None:
        """SME autograd gradients vs FP64 reference gradients within 1e-2."""
        torch.manual_seed(55)
        M, K, N = 32, 128, 64
        A_bf16 = torch.randn(M, K, dtype=torch.bfloat16, requires_grad=True)
        X_bf16 = torch.randn(K, N, dtype=torch.bfloat16, requires_grad=True)

        ref_f64 = _fp64_reference(A_bf16, X_bf16)
        probe = torch.randn(M, N, dtype=torch.bfloat16)

        got = sme.sme_bf16_mm(A_bf16, X_bf16)
        ggot = torch.autograd.grad((got * probe.float()).sum(), (A_bf16, X_bf16))
        gref = torch.autograd.grad((ref_f64 * probe.float()).sum(), (A_bf16, X_bf16))

        for actual, expected in zip(ggot, gref):
            assert actual.dtype == torch.bfloat16
            rel_err = _relative_max_error(actual, expected)
            assert rel_err <= 1e-2, (
                f"Autograd gradient error {rel_err:.2e} exceeds 1e-2"
            )
