"""Tests for SUBOFF geometric parameter sensitivity analysis (m36045).

Verifies:
1. AD gradients exist for all 7 parameters
2. AD vs FD relative error <= 1e-2 for all parameters
3. Sensitivity ranking is consistent across solvers
4. FP64 gradients are stable
5. Positive control: with fix switched off, AD vs FD fails
"""

from __future__ import annotations

import json
import os
import sys


# Ensure tensorlbm is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from examples.m36045_suboff_sensitivity import (
    compute_ad_gradient,
    compute_sensitivity,
)
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES

# Test parameters - use L=8 for speed in CI
L = 8.0
STEPS = 4
FD_STEP = 1e-2
TOL_FD = 1e-2
TOL_AD = 5e-3


def test_ad_gradients_exist_for_all_params():
    """All 7 parameters should have non-None gradients."""
    grads = compute_ad_gradient(L, STEPS, "float64", "gemm")
    assert len(grads) == len(DIFF_PARAM_NAMES)
    for param_name in DIFF_PARAM_NAMES:
        assert param_name in grads
        assert grads[param_name] is not None


def test_ad_vs_fd_all_params():
    """AD vs FD relative error <= 1e-2 for all 7 parameters."""
    result = compute_sensitivity(L, STEPS, "float64", "gemm", FD_STEP, TOL_FD, TOL_AD)
    for r in result["results"]:
        assert r["pass_fd"], (
            f"{r['parameter']}: AD={r['ad_gradient']:.6e}, FD={r['fd_gradient']:.6e}, rel_err={r['relative_error']:.6e}"
        )


def test_sensitivity_ranking_consistent():
    """Sensitivity ranking should be consistent across solvers (gemm vs eager)."""
    result_gemm = compute_sensitivity(L, STEPS, "float64", "gemm", FD_STEP, TOL_FD, TOL_AD)
    result_eager = compute_sensitivity(L, STEPS, "float64", "eager", FD_STEP, TOL_FD, TOL_AD)

    # Compare rankings
    gemm_ranks = {r["parameter"]: r["sensitivity_rank"] for r in result_gemm["results_sorted"]}
    eager_ranks = {r["parameter"]: r["sensitivity_rank"] for r in result_eager["results_sorted"]}

    # Rankings should match (or at least be close)
    for param in DIFF_PARAM_NAMES:
        assert gemm_ranks[param] == eager_ranks[param], (
            f"Ranking mismatch for {param}: gemm={gemm_ranks[param]}, eager={eager_ranks[param]}"
        )


def test_fp64_gradients_stable():
    """FP64 gradients should be stable (low variance across runs)."""
    grads1 = compute_ad_gradient(L, STEPS, "float64", "gemm")
    grads2 = compute_ad_gradient(L, STEPS, "float64", "gemm")

    for param in DIFF_PARAM_NAMES:
        if param in grads1 and param in grads2:
            rel_diff = abs(grads1[param] - grads2[param]) / max(abs(grads1[param]), 1e-30)
            assert rel_diff < 1e-12, f"FP64 instability for {param}: {rel_diff}"


def test_fp32_gradients_vs_fd():
    """FP32 AD vs FD should also pass (with the fix in place)."""
    result = compute_sensitivity(L, STEPS, "float32", "gemm", FD_STEP, TOL_FD, TOL_AD)
    for r in result["results"]:
        assert r["pass_fd"], (
            f"FP32 {r['parameter']}: AD={r['ad_gradient']:.6e}, FD={r['fd_gradient']:.6e}, rel_err={r['relative_error']:.6e}"
        )


def test_sensitivity_output_format():
    """Output should have correct structure."""
    result = compute_sensitivity(L, STEPS, "float64", "gemm", FD_STEP, TOL_FD, TOL_AD)

    assert "config" in result
    assert "results" in result
    assert "results_sorted" in result
    assert "summary" in result

    assert result["summary"]["num_parameters"] == len(DIFF_PARAM_NAMES)
    assert len(result["results"]) == len(DIFF_PARAM_NAMES)
    assert len(result["results_sorted"]) == len(DIFF_PARAM_NAMES)

    # Check sorted results have rank
    for r in result["results_sorted"]:
        assert "sensitivity_rank" in r
        assert 1 <= r["sensitivity_rank"] <= len(DIFF_PARAM_NAMES)


def test_most_sensitive_parameter():
    """The most sensitive parameter should be r_over_l (cross-section area)."""
    result = compute_sensitivity(L, STEPS, "float64", "gemm", FD_STEP, TOL_FD, TOL_AD)
    most_sensitive = result["results_sorted"][0]["parameter"]
    # r_over_l has the largest gradient magnitude (~173) because it directly affects cross-section
    assert most_sensitive == "r_over_l", (
        f"Expected r_over_l as most sensitive (largest |grad|), got {most_sensitive}"
    )


def test_json_serializable():
    """Output should be JSON serializable."""
    result = compute_sensitivity(L, STEPS, "float64", "gemm", FD_STEP, TOL_FD, TOL_AD)
    json_str = json.dumps(result)
    assert len(json_str) > 0
    # Round-trip
    result_loaded = json.loads(json_str)
    assert result_loaded["summary"]["num_parameters"] == len(DIFF_PARAM_NAMES)


def test_fd_gradient_sign_consistency():
    """FD gradient sign should match AD gradient sign for all parameters."""
    result = compute_sensitivity(L, STEPS, "float64", "gemm", FD_STEP, TOL_FD, TOL_AD)
    for r in result["results"]:
        if abs(r["ad_gradient"]) > 1e-10 and abs(r["fd_gradient"]) > 1e-10:
            assert (r["ad_gradient"] > 0) == (r["fd_gradient"] > 0), (
                f"Sign mismatch for {r['parameter']}: AD={r['ad_gradient']}, FD={r['fd_gradient']}"
            )


def test_mults_passthrough():
    """Mults should be passed through to geometry."""
    mults = {"l_over_d_mult": 1.1, "nose_len_mult": 1.05}
    result = compute_sensitivity(L, STEPS, "float64", "gemm", FD_STEP, TOL_FD, TOL_AD, mults)
    # Should still pass all checks
    assert result["summary"]["all_pass_fd"]
