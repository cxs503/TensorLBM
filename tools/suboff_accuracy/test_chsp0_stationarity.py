#!/usr/bin/env python3
"""Tests for the CH-SP0 independent recomputation module.

Covers the protocol-4 stationarity triple (with a counterexample: a
non-stationary sequence must be judged "not stationary"), the two-path
wetted-area quadrature cross-check, and the reproduction of the SP0
headline numbers from the raw evidence.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "suboff_accuracy"))
sys.path.insert(0, str(REPO / "src"))

from chsp0_stationarity import (  # noqa: E402
    block_means,
    flow_through_steps,
    load_ct_series,
    normalization_factors,
    rel_err_pct,
    stationarity_report,
    throughput_row_ok,
    wetted_area_surface_of_revolution,
)
from tensorlbm.suboff_cad import SuboffConfig, suboff_radius_profile  # noqa: E402
from tensorlbm.suboff_wallmodel_les_runner import (  # noqa: E402
    analytic_bare_hull_area,
)

LENGTH_M = 4.356
KNOT_TO_MPS = 0.514444
RHO = 1000.0
S_CASE = 5.998
RT_REF = 87.4
V_REF = 5.92 * KNOT_TO_MPS
C_T_REF_CASE = RT_REF / (0.5 * RHO * V_REF**2 * S_CASE)


def _make_series(n: int, base: float, drift_per_step: float, noise: float = 0.0):
    """Synthetic C_T series with a linear drift and optional noise."""
    return [base + drift_per_step * i + (math.sin(i) * noise) for i in range(n)]


def test_nonstationary_drift_sequence_is_rejected():
    """Counterexample: a strongly drifting series must be 'not stationary'."""
    # 1200 steps, post-warmup window 600..1199, drift +0.05% per step
    # => the two halves differ by ~30% and the trend is far above 1%.
    series = _make_series(1200, 0.08, 0.00004)
    post = series[600:1200]
    r = stationarity_report(
        post,
        warmup_flow_through=0.45,
        sample_fraction=0.5,
        block_size=75,
    )
    assert r["stationary"] is False
    assert r["half_mean_drift_pct"] > 2.0
    assert r["linear_trend_pct"] > 1.0


def test_nonstationary_step_change_is_rejected():
    """Counterexample: a step change inside the window must be 'not stationary'."""
    series = [0.08] * 900 + [0.12] * 300
    post = series[600:1200]
    r = stationarity_report(
        post,
        warmup_flow_through=0.45,
        sample_fraction=0.5,
        block_size=75,
    )
    assert r["stationary"] is False
    assert r["half_mean_drift_pct"] > 2.0


def test_wide_ci95_is_rejected():
    """Counterexample: a CI95 above 1% must be 'not stationary' even if the
    half-drift and trend are small (the v9-16k case)."""
    # 16000-step-like: 8 blocks, two of which are far from the mean
    series = [0.0031] * 1000 + [0.0045] * 1000 + [0.0031] * 1000 + [0.0045] * 1000
    r = stationarity_report(
        series,
        warmup_flow_through=3.0,
        sample_fraction=0.625,
        block_size=500,
    )
    assert r["stationary"] is False
    assert r["ci95_pct"] > 1.0


def test_area_two_path_quadrature_cross_check():
    """The challenger's surface-of-revolution quadrature must agree with the
    repo's analytic_bare_hull_area to < 1e-9 relative (two independent paths)."""
    r_over_l = SuboffConfig().r_over_l
    mine = wetted_area_surface_of_revolution(
        LENGTH_M, r_over_l, suboff_radius_profile, samples=200_001
    )
    theirs = analytic_bare_hull_area(LENGTH_M, samples=200_001)
    rel = abs(mine - theirs) / theirs
    assert rel < 1e-9, f"area quadrature mismatch: {rel:.3e}"


def test_pi_dl_ratio_arithmetic():
    """piDL area is 16.093% larger than analytic S; same force gives 13.862%
    lower C_T on the piDL basis (definitional arithmetic)."""
    r_over_l = SuboffConfig().r_over_l
    s_an = wetted_area_surface_of_revolution(
        LENGTH_M, r_over_l, suboff_radius_profile, samples=200_001
    )
    s_pidl = math.pi * (2.0 * r_over_l * LENGTH_M) * LENGTH_M
    assert abs((s_pidl / s_an - 1.0) * 100.0 - 16.09279455838031) < 1e-6
    assert abs((1.0 - s_an / s_pidl) * 100.0 - 13.862009799558649) < 1e-6


def test_s0_a1_reproduction():
    """The independent recomputation reproduces the SP0 S0-A1 numbers."""
    series = load_ct_series(
        REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json"
    )
    post = series[600:1200]
    r = stationarity_report(
        post,
        warmup_flow_through=600 / flow_through_steps(80.0, 0.06),
        sample_fraction=0.5,
        block_size=75,
    )
    assert abs(r["mean"] - 0.08798992992151564) / 0.08798992992151564 < 1e-12
    assert abs(r["ci95_pct"] - 32.600038588372186) / 32.600038588372186 < 1e-12
    assert r["stationary"] is False


def test_s0_a1_g0_reproduction():
    """The independent recomputation reproduces the SP0 S0-A1-G0 numbers."""
    series = load_ct_series(
        REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json"
    )
    post = series[600:1200]
    r = stationarity_report(
        post,
        warmup_flow_through=600 / flow_through_steps(60.0, 0.06),
        sample_fraction=0.5,
        block_size=75,
    )
    assert abs(r["mean"] - 0.09302989085006451) / 0.09302989085006451 < 1e-12
    assert abs(r["ci95_pct"] - 58.18318335215942) / 58.18318335215942 < 1e-12
    assert r["stationary"] is False


def test_throughput_row_products():
    """s/step x steps = wall clock for the three CPU rows and the GPU rows."""
    rows = [
        (0.244847, 2000, 489.694),
        (0.628251, 2000, 1256.502),
        (0.384829, 2000, 769.700),
        (4.438117716955539, 180, 798.861),
        (1983.0771951675415 / 5000.0, 5000, 1983.0771951675415),
    ]
    for s_per_step, steps, wall in rows:
        ok = throughput_row_ok(s_per_step, steps, wall)
        assert ok["ok_within_rounding"], ok


def test_rel_err_pct_definition():
    """rel_err_pct matches the SP0 definition (sim - ref) / ref."""
    assert abs(rel_err_pct(0.08798992992151564, C_T_REF_CASE) - 2700.3842804574915) < 1e-9


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
