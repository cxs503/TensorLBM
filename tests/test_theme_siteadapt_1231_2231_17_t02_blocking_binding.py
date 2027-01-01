"""Pytest suite for T02: SME FP64 GEMM blocking & binding variant routes.

Validates that the newly added ``blocked_sme`` and ``bound_sme`` routes in
``benchmarks.sme_f64_gemm_benchmark.run_micro`` correctly tile/bind and produce
results equivalent to the base ``sme`` route (relative max error ≤ 1e-12).

Because the SME kernel may be disabled in the CI container (``TENSORLBM_SME_F64_GEMM``),
this test mocks ``sme.try_sme_f64_mm_out`` to always succeed and write correct
results, allowing us to verify the wrapper logic (blocking tiling, affinity setup)
independently of the kernel's runtime availability.

Run with::

    pytest tests/test_theme_siteadapt_1231_2231_17_t02_blocking_binding.py -v

Exit code 0 = all checks passed; 1 = any check failed.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest
import torch

# Ensure the benchmark module is importable.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import sme_f64_gemm_benchmark as bench
from sme_f64_gemm_benchmark import (
    _blocked_sme_mm_out,
    _bound_sme_mm_out,
    _relative_max_error,
    _sme_mm_out,
)

# ---------------------------------------------------------------------------
# Thresholds (pre-declared, not tuned to results)
# ---------------------------------------------------------------------------
RELATIVE_MAX_ERROR_TOL = 1e-12
SMOKE_SHAPES = [(19, 19, 64), (27, 19, 64), (64, 64, 64)]
SMOKE_THREADS = 2


def _mock_sme_mm_out(A, X, out, *, threads=None):
    """Mock SME: always succeed, accumulate A@X into out.

    Callers must zero *out* before the first invocation.
    """
    out.add_(torch.matmul(A, X))
    return True


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=SMOKE_SHAPES)
def smoke_tensors(request):
    """Random FP64 tensors for a given shape (M, K, N)."""
    M, K, N = request.param
    torch.manual_seed(42 + M + K + N)
    A = torch.randn(M, K, dtype=torch.float64)
    X = torch.randn(K, N, dtype=torch.float64)
    out = torch.empty(M, N, dtype=torch.float64)
    ref = torch.matmul(A, X)
    return A, X, out, ref, request.param


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@patch.object(bench.sme, "try_sme_f64_mm_out", _mock_sme_mm_out)
def test_blocked_sme_equivalence(smoke_tensors):
    """blocked_sme must match torch reference within RELATIVE_MAX_ERROR_TOL."""
    A, X, out, ref, shape = smoke_tensors
    out.zero_()
    ok = _blocked_sme_mm_out(A, X, out, SMOKE_THREADS, block=64)
    assert ok, f"blocked_sme returned False for shape {shape}"
    rel = _relative_max_error(out, ref)
    assert rel <= RELATIVE_MAX_ERROR_TOL, (
        f"blocked_sme relative max error {rel:.3e} > {RELATIVE_MAX_ERROR_TOL}"
    )


@patch.object(bench.sme, "try_sme_f64_mm_out", _mock_sme_mm_out)
def test_bound_sme_equivalence(smoke_tensors):
    """bound_sme must match torch reference within RELATIVE_MAX_ERROR_TOL."""
    A, X, out, ref, shape = smoke_tensors
    out.zero_()
    ok = _bound_sme_mm_out(A, X, out, SMOKE_THREADS)
    assert ok, f"bound_sme returned False for shape {shape}"
    rel = _relative_max_error(out, ref)
    assert rel <= RELATIVE_MAX_ERROR_TOL, (
        f"bound_sme relative max error {rel:.3e} > {RELATIVE_MAX_ERROR_TOL}"
    )


@patch.object(bench.sme, "try_sme_f64_mm_out", _mock_sme_mm_out)
def test_blocked_vs_sme_equivalence(smoke_tensors):
    """blocked_sme and sme must agree with each other (not just ref)."""
    A, X, out_blocked, ref, shape = smoke_tensors
    out_blocked.zero_()
    ok_b = _blocked_sme_mm_out(A, X, out_blocked, SMOKE_THREADS, block=64)
    assert ok_b

    out_sme = torch.zeros_like(out_blocked)
    ok_s = _sme_mm_out(A, X, out_sme, SMOKE_THREADS)
    assert ok_s

    rel = _relative_max_error(out_blocked, out_sme)
    assert rel <= RELATIVE_MAX_ERROR_TOL, (
        f"blocked_sme vs sme relative max error {rel:.3e} > {RELATIVE_MAX_ERROR_TOL}"
    )


@patch.object(bench.sme, "try_sme_f64_mm_out", _mock_sme_mm_out)
def test_bound_vs_sme_equivalence(smoke_tensors):
    """bound_sme and sme must agree with each other."""
    A, X, out_bound, ref, shape = smoke_tensors
    out_bound.zero_()
    ok_b = _bound_sme_mm_out(A, X, out_bound, SMOKE_THREADS)
    assert ok_b

    out_sme = torch.zeros_like(out_bound)
    ok_s = _sme_mm_out(A, X, out_sme, SMOKE_THREADS)
    assert ok_s

    rel = _relative_max_error(out_bound, out_sme)
    assert rel <= RELATIVE_MAX_ERROR_TOL, (
        f"bound_sme vs sme relative max error {rel:.3e} > {RELATIVE_MAX_ERROR_TOL}"
    )


@patch.object(bench.sme, "try_sme_f64_mm_out", _mock_sme_mm_out)
def test_blocked_sme_timing(smoke_tensors):
    """blocked_sme must produce valid timing data (median_s > 0)."""
    A, X, out, ref, shape = smoke_tensors
    out.zero_()
    fn = lambda: _blocked_sme_mm_out(A, X, out, SMOKE_THREADS, block=64)
    timing = bench._measure(fn, 3, 1, out=out, reference=ref, tolerance=RELATIVE_MAX_ERROR_TOL, route="blocked_sme")
    assert timing["median_s"] > 0, "blocked_sme median_s is zero or missing"



@patch.object(bench.sme, "try_sme_f64_mm_out", _mock_sme_mm_out)
def test_blocked_sme_tiling_correctness():
    """Verify that blocked_sme correctly tiles along K and accumulates."""
    M, K, N = 100, 50, 80
    torch.manual_seed(99)
    A = torch.randn(M, K, dtype=torch.float64)
    X = torch.randn(K, N, dtype=torch.float64)
    out = torch.zeros(M, N, dtype=torch.float64)
    ref = torch.matmul(A, X)

    # Use block=13 (doesn't divide 50 evenly) to test partial tiles
    _blocked_sme_mm_out(A, X, out, threads=2, block=13)
    rel = _relative_max_error(out, ref)
    assert rel <= RELATIVE_MAX_ERROR_TOL, (
        f"blocked_sme tiling error {rel:.3e} > {RELATIVE_MAX_ERROR_TOL}"
    )


@patch.object(bench.sme, "try_sme_f64_mm_out", _mock_sme_mm_out)
def test_bound_sme_affinity_fallback():
    """bound_sme must not crash when sched_setaffinity is unavailable."""
    M, K, N = 19, 19, 64
    torch.manual_seed(1)
    A = torch.randn(M, K, dtype=torch.float64)
    X = torch.randn(K, N, dtype=torch.float64)
    out = torch.empty(M, N, dtype=torch.float64)

    # Mock sched_setaffinity to raise OSError (simulating container restriction)
    original_setaffinity = os.sched_setaffinity
    os.sched_setaffinity = lambda *a, **k: (_ for _ in ()).throw(OSError("affinity not supported"))
    try:
        ok = _bound_sme_mm_out(A, X, out, SMOKE_THREADS)
        assert ok, "bound_sme should fallback gracefully"
    finally:
        os.sched_setaffinity = original_setaffinity
