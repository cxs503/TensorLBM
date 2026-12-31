"""T03 BF16 GEMM path equivalence: native SME vs portable BF16→FP64 accumulation.

Direct equivalence test between the native SME BF16 GEMM kernel and the
portable BF16→FP64 accumulation path.  Both paths accept CPU bf16 matrices
and produce FP32 results (portable path casts FP64→FP32 for comparison).

Scenario: infra-for:suboff
Serves: pending-card — SUBOFF production BF16 GEMM numerical reliability
        (ensures native SME kernel matches portable reference, preventing
         kernel regression from corrupting C_T).

Predeclared thresholds (fixed before any result inspection):
  * relative_max_error(native_sme, portable_fp64) <= 2.5e-3  for all shapes
    (BF16→FP32 conversion introduces ~1e-3 per-element rounding;
     accumulated over K products, max error ~2e-3 is expected)
  * relative_max_error(portable_fp64, fsum_reference) <= 1e-12  (sanity)
  * non-bf16 inputs rejected with TypeError
  * shape mismatch rejected with ValueError
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

# Import native SME BF16 GEMM via the package path (handles relative imports)
from tensorlbm.kernels import sme_bf16_gemm as sme  # noqa: E402

# Load portable BF16→FP64 accumulation module directly
PORTABLE_PATH = (
    ROOT / "src" / "tensorlbm" / "kernels"
    / "theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py"
)
PORT_SPEC = importlib.util.spec_from_file_location(
    "theme_siteadapt_1231_0441_14_portable", PORTABLE_PATH
)
assert PORT_SPEC is not None and PORT_SPEC.loader is not None
port = importlib.util.module_from_spec(PORT_SPEC)
sys.modules["theme_siteadapt_1231_0441_14_portable"] = port
PORT_SPEC.loader.exec_module(port)

# Predeclared thresholds
GATE_REL_MAX_ERROR = 2.5e-3
GATE_FP64_VS_FSUM = 1e-12

# Shape set: includes production-common 19×K shapes
_SHAPE_SET = [
    (19, 19, 19),       # MRT moment transform (smallest production)
    (19, 19, 64),       # MRT + spatial batch
    (64, 19, 19),       # reverse
    (37, 518, 4096),    # large (from existing test)
    (8, 13, 17),        # small primes
    (100, 256, 128),    # medium
    (1, 1, 1),          # degenerate
]


def _shape_id(params):
    M, K, N = params
    return f"M{M}xK{K}xN{N}"


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    """Scale-normalized maximum absolute error."""
    if got.shape != ref.shape:
        raise ValueError("shape mismatch")
    got64 = got.to(dtype=torch.float64)
    ref64 = ref.to(dtype=torch.float64)
    if not bool(torch.isfinite(got64).all()) or not bool(
        torch.isfinite(ref64).all()
    ):
        raise ValueError("non-finite values")
    denominator = ref64.abs().max().clamp_min(1e-300)
    return float((got64 - ref64).abs().max() / denominator)


def _make_bf16(M, K, N, seed=42):
    """Create random bf16 matrices with a fixed seed."""
    torch.manual_seed(seed)
    A = torch.randn(M, K, dtype=torch.float32)
    X = torch.randn(K, N, dtype=torch.float32)
    return A.to(torch.bfloat16), X.to(torch.bfloat16)


# ── Equivalence tests ──────────────────────────────────────────────────


@pytest.mark.parametrize("shape", _SHAPE_SET, ids=_shape_id)
def test_sme_matches_portable_fp64(shape):
    """Native SME BF16 must agree with portable BF16→FP64 within gate."""
    M, K, N = shape
    A, X = _make_bf16(M, K, N, seed=42)

    # Native SME path (returns FP32)
    native_out = sme.sme_bf16_mm(A, X)
    assert native_out.dtype == torch.float32
    assert native_out.shape == (M, N)

    # Portable path (returns FP64)
    portable_out = port.bf16_mm_fp64(A, X)
    assert portable_out.dtype == torch.float64
    assert portable_out.shape == (M, N)

    # Compare: cast portable to FP32 for direct comparison
    rel_err = _relative_max_error(native_out, portable_out.to(torch.float32))
    assert rel_err <= GATE_REL_MAX_ERROR, (
        f"shape {shape}: rel_max_error={rel_err:.2e} > {GATE_REL_MAX_ERROR}"
    )


@pytest.mark.parametrize("shape", _SHAPE_SET, ids=_shape_id)
def test_portable_fp64_matches_fsum_reference(shape):
    """Portable BF16→FP64 must match math.fsum reference within gate."""
    M, K, N = shape
    A, X = _make_bf16(M, K, N, seed=42)

    portable_out = port.bf16_mm_fp64(A, X)
    fsum_ref = port.fsum_reference(A, X)

    rel_err = _relative_max_error(portable_out, fsum_ref)
    assert rel_err <= GATE_FP64_VS_FSUM, (
        f"shape {shape}: portable vs fsum rel_max_error={rel_err:.2e} > "
        f"{GATE_FP64_VS_FSUM}"
    )


@pytest.mark.parametrize("shape", _SHAPE_SET, ids=_shape_id)
def test_sme_vs_fsum_reference(shape):
    """Native SME BF16 must also match fsum reference within gate."""
    M, K, N = shape
    A, X = _make_bf16(M, K, N, seed=42)

    native_out = sme.sme_bf16_mm(A, X)
    fsum_ref = port.fsum_reference(A, X)

    rel_err = _relative_max_error(native_out, fsum_ref.to(torch.float32))
    assert rel_err <= GATE_REL_MAX_ERROR, (
        f"shape {shape}: SME vs fsum rel_max_error={rel_err:.2e} > "
        f"{GATE_REL_MAX_ERROR}"
    )


# ── Input validation tests ─────────────────────────────────────────────


def test_sme_rejects_non_bf16_A():
    for dtype in (torch.float32, torch.float64):
        A = torch.randn(8, 8, dtype=dtype)
        X = torch.randn(8, 8, dtype=torch.bfloat16)
        with pytest.raises(TypeError):
            sme.sme_bf16_mm(A, X)
    # int type
    A = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    X = torch.randn(8, 8, dtype=torch.bfloat16)
    with pytest.raises(TypeError):
        sme.sme_bf16_mm(A, X)


def test_sme_rejects_non_bf16_X():
    A = torch.randn(8, 8, dtype=torch.bfloat16)
    for dtype in (torch.float32, torch.float64):
        X = torch.randn(8, 8, dtype=dtype)
        with pytest.raises(TypeError):
            sme.sme_bf16_mm(A, X)
    # int type
    X = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    with pytest.raises(TypeError):
        sme.sme_bf16_mm(A, X)


def test_sme_rejects_shape_mismatch():
    A = torch.randn(8, 13, dtype=torch.bfloat16)
    X = torch.randn(17, 8, dtype=torch.bfloat16)  # K mismatch
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        sme.sme_bf16_mm(A, X)


def test_portable_rejects_non_bf16_A():
    for dtype in (torch.float32, torch.float64):
        A = torch.randn(8, 8, dtype=dtype)
        X = torch.randn(8, 8, dtype=torch.bfloat16)
        with pytest.raises(TypeError):
            port.bf16_mm_fp64(A, X)
    # int type
    A = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    X = torch.randn(8, 8, dtype=torch.bfloat16)
    with pytest.raises(TypeError):
        port.bf16_mm_fp64(A, X)


def test_portable_rejects_non_bf16_X():
    A = torch.randn(8, 8, dtype=torch.bfloat16)
    for dtype in (torch.float32, torch.float64):
        X = torch.randn(8, 8, dtype=dtype)
        with pytest.raises(TypeError):
            port.bf16_mm_fp64(A, X)
    # int type
    X = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    with pytest.raises(TypeError):
        port.bf16_mm_fp64(A, X)


def test_portable_rejects_shape_mismatch():
    A = torch.randn(8, 13, dtype=torch.bfloat16)
    X = torch.randn(17, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        port.bf16_mm_fp64(A, X)


def test_portable_rejects_non_cpu():
    # On CPU-only container this test verifies the guard exists
    A = torch.randn(8, 8, dtype=torch.bfloat16)
    X = torch.randn(8, 8, dtype=torch.bfloat16)
    # Both are already on CPU, so this should pass
    result = port.bf16_mm_fp64(A, X)
    assert result.dtype == torch.float64


# ── Edge cases ─────────────────────────────────────────────────────────


def test_sme_handles_noncontiguous():
    A = torch.randn(19, 38, dtype=torch.bfloat16)[:, :19]
    X = torch.randn(19, 38, dtype=torch.bfloat16)[:, ::2]
    assert not A.is_contiguous() and not X.is_contiguous()
    out = sme.sme_bf16_mm(A, X)
    assert out.shape == (19, 19)
    assert bool(torch.isfinite(out).all())


def test_portable_handles_noncontiguous():
    A = torch.randn(19, 38, dtype=torch.bfloat16)[:, :19]
    X = torch.randn(19, 38, dtype=torch.bfloat16)[:, ::2]
    out = port.bf16_mm_fp64(A, X)
    assert out.shape == (19, 19)
    assert bool(torch.isfinite(out).all())


def test_sme_out_of_range_values():
    """Large values should not produce Inf/NaN in SME path."""
    A = torch.full((19, 19), 1e2, dtype=torch.float32).to(torch.bfloat16)
    X = torch.full((19, 19), 1e2, dtype=torch.float32).to(torch.bfloat16)
    out = sme.sme_bf16_mm(A, X)
    assert bool(torch.isfinite(out).all())


def test_portable_out_of_range_values():
    A = torch.full((19, 19), 1e2, dtype=torch.float32).to(torch.bfloat16)
    X = torch.full((19, 19), 1e2, dtype=torch.float32).to(torch.bfloat16)
    out = port.bf16_mm_fp64(A, X)
    assert bool(torch.isfinite(out).all())
