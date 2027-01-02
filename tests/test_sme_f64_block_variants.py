"""Numerical consistency tests for SME FP64 GEMM block variants.

Tests five block configurations of the blocked SME GEMM route against a
whole-matrix ``torch.mm`` reference.  Relative error must be <= 1e-12.

When the SME runtime is unavailable (e.g. container without SVE/SME), the
SME-specific tests are skipped and the portable blocked path is exercised
instead.

File: tests/test_sme_f64_block_variants.py
Task: m37975 / theme-siteadapt-0101-1606-44
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "sme_f64_gemm_benchmark.py"
VARIANTS_SCRIPT = ROOT / "benchmarks" / "theme-siteadapt-1229-2143-27_sme_f64_variants.py"

# ---------------------------------------------------------------------------
# Import the benchmark module (contains _blocked_sme_mm_out)
# ---------------------------------------------------------------------------
_SPEC = importlib.util.spec_from_file_location("sme_f64_bench", BENCHMARK)
assert _SPEC is not None and _SPEC.loader is not None
_bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_bench)

# Import the variants module (contains blocked_mm_out with configurable leaf)
_SPEC2 = importlib.util.spec_from_file_location("sme_f64_variants", VARIANTS_SCRIPT)
assert _SPEC2 is not None and _SPEC2.loader is not None
_VARIANTS = importlib.util.module_from_spec(_SPEC2)
_SPEC2.loader.exec_module(_VARIANTS)

from tensorlbm.kernels import sme_f64_gemm as sme

# ---------------------------------------------------------------------------
# Five block configurations (M_block, K_block, N_block)
# ---------------------------------------------------------------------------
BLOCK_CONFIGS = (
    (8, 8, 32),
    (16, 16, 64),
    (32, 32, 128),
    (64, 64, 256),
    (128, 128, 128),
)

# Shapes that exercise different K-dimension sizes (must be >= max K_block)
TEST_SHAPES = (
    (19, 19, 257),   # D3Q19-like small
    (64, 64, 64),    # square
    (128, 128, 128), # larger square
    (27, 19, 512),   # D3Q27-like
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def _matrices(shape: tuple[int, int, int] = (64, 64, 64)):
    rows, inner, columns = shape
    gen = torch.Generator().manual_seed(42)
    left = torch.randn(rows, inner, dtype=torch.float64, generator=gen)
    right = torch.randn(inner, columns, dtype=torch.float64, generator=gen)
    out = torch.empty(rows, columns, dtype=torch.float64)
    return left, right, out


# ---------------------------------------------------------------------------
# SME-specific tests (skip when SME unavailable)
# ---------------------------------------------------------------------------

_SME_AVAILABLE = pytest.mark.skipif(
    not sme.available(),
    reason=f"SME FP64 kernel unavailable: {sme.last_error() or 'unknown'}",
)


@_SME_AVAILABLE
@pytest.mark.parametrize("shape", TEST_SHAPES)
@pytest.mark.parametrize("block_cfg", BLOCK_CONFIGS)
def test_blocked_sme_matches_torch_reference(shape, block_cfg):
    """Blocked SME GEMM (single-K-block) must match torch.mm within tolerance."""
    left, right, out = _matrices(shape)
    reference = torch.mm(left, right)
    block = block_cfg[1]  # K_block
    ok = _bench._blocked_sme_mm_out(left, right, out, threads=1, block=block)
    assert ok is True, f"blocked SME returned False for shape {shape} block={block}"
    assert bool(torch.isfinite(out).all().item())
    assert _relative_max_error(out, reference) <= 1e-12


@_SME_AVAILABLE
@pytest.mark.parametrize("shape", TEST_SHAPES)
def test_blocked_sme_consistent_across_block_sizes(shape):
    """Different block sizes should all produce results within tolerance of each other."""
    left, right, _ = _matrices(shape)
    ref = torch.mm(left, right)
    results = []
    for block_cfg in BLOCK_CONFIGS:
        out = torch.empty_like(ref)
        block = block_cfg[1]
        ok = _bench._blocked_sme_mm_out(left, right, out, threads=1, block=block)
        if ok:
            results.append(out)
    # All successful runs should agree with each other
    for i in range(1, len(results)):
        assert _relative_max_error(results[i], results[0]) <= 1e-12


# ---------------------------------------------------------------------------
# Portable blocked path tests (always runnable in container)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", TEST_SHAPES)
@pytest.mark.parametrize("block_cfg", BLOCK_CONFIGS)
def test_blocked_portable_matches_torch_reference(shape, block_cfg):
    """Blocked GEMM with portable leaf must match torch.mm within tolerance."""
    left, right, out = _matrices(shape)
    reference = torch.mm(left, right)
    _VARIANTS.blocked_mm_out(left, right, out, *block_cfg, leaf=_VARIANTS._portable_leaf)
    assert bool(torch.isfinite(out).all().item())
    assert _relative_max_error(out, reference) <= _VARIANTS.FP64_TOLERANCE


@pytest.mark.parametrize("shape", TEST_SHAPES)
def test_blocked_portable_consistent_across_block_sizes(shape):
    """Different block sizes should all produce results within tolerance of each other."""
    left, right, _ = _matrices(shape)
    ref = torch.mm(left, right)
    results = []
    for block_cfg in BLOCK_CONFIGS:
        out = torch.empty_like(ref)
        _VARIANTS.blocked_mm_out(left, right, out, *block_cfg, leaf=_VARIANTS._portable_leaf)
        results.append(out)
    for i in range(1, len(results)):
        assert _relative_max_error(results[i], results[0]) <= _VARIANTS.FP64_TOLERANCE


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("block_cfg", BLOCK_CONFIGS)
def test_blocked_portable_handles_non_divisible_k(block_cfg):
    """Blocked GEMM must handle K not divisible by block size."""
    # K=23 is not divisible by any block in BLOCK_CONFIGS
    left = torch.randn(19, 23, dtype=torch.float64)
    right = torch.randn(23, 64, dtype=torch.float64)
    out = torch.empty(19, 64, dtype=torch.float64)
    ref = torch.mm(left, right)
    _VARIANTS.blocked_mm_out(left, right, out, *block_cfg, leaf=_VARIANTS._portable_leaf)
    assert _relative_max_error(out, ref) <= _VARIANTS.FP64_TOLERANCE


@pytest.mark.parametrize("block_cfg", BLOCK_CONFIGS)
def test_blocked_portable_handles_non_divisible_m(block_cfg):
    """Blocked GEMM must handle M not divisible by block size."""
    left = torch.randn(23, 64, dtype=torch.float64)
    right = torch.randn(64, 64, dtype=torch.float64)
    out = torch.empty(23, 64, dtype=torch.float64)
    ref = torch.mm(left, right)
    _VARIANTS.blocked_mm_out(left, right, out, *block_cfg, leaf=_VARIANTS._portable_leaf)
    assert _relative_max_error(out, ref) <= _VARIANTS.FP64_TOLERANCE


@pytest.mark.parametrize("block_cfg", BLOCK_CONFIGS)
def test_blocked_portable_handles_non_divisible_n(block_cfg):
    """Blocked GEMM must handle N not divisible by block size."""
    left = torch.randn(64, 64, dtype=torch.float64)
    right = torch.randn(64, 23, dtype=torch.float64)
    out = torch.empty(64, 23, dtype=torch.float64)
    ref = torch.mm(left, right)
    _VARIANTS.blocked_mm_out(left, right, out, *block_cfg, leaf=_VARIANTS._portable_leaf)
    assert _relative_max_error(out, ref) <= _VARIANTS.FP64_TOLERANCE


# ---------------------------------------------------------------------------
# SME leaf tests (skip when SME unavailable)
# ---------------------------------------------------------------------------

@_SME_AVAILABLE
@pytest.mark.parametrize("shape", TEST_SHAPES)
@pytest.mark.parametrize("block_cfg", BLOCK_CONFIGS)
def test_blocked_sme_leaf_matches_torch_reference(shape, block_cfg):
    """Blocked GEMM with SME leaf must match torch.mm within tolerance."""
    left, right, out = _matrices(shape)
    reference = torch.mm(left, right)
    _VARIANTS.blocked_mm_out(left, right, out, *block_cfg, leaf=_VARIANTS._sme_leaf)
    assert bool(torch.isfinite(out).all().item())
    assert _relative_max_error(out, reference) <= _VARIANTS.FP64_TOLERANCE


# ---------------------------------------------------------------------------
# Smoke test: all 5 configs x 3 shapes in < 30s
# ---------------------------------------------------------------------------

def test_smoke_all_configs_under_30s():
    """Run all portable blocked configs x shapes and verify total time < 30s."""
    import time

    start = time.monotonic()
    passed = 0
    for shape in TEST_SHAPES:
        for block_cfg in BLOCK_CONFIGS:
            left, right, out = _matrices(shape)
            ref = torch.mm(left, right)
            _VARIANTS.blocked_mm_out(left, right, out, *block_cfg, leaf=_VARIANTS._portable_leaf)
            err = _relative_max_error(out, ref)
            assert err <= _VARIANTS.FP64_TOLERANCE, f"shape={shape} block={block_cfg} err={err}"
            passed += 1
    elapsed = time.monotonic() - start
    assert elapsed < 30, f"Smoke test took {elapsed:.1f}s, expected < 30s"
    assert passed == len(TEST_SHAPES) * len(BLOCK_CONFIGS)
