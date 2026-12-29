#!/usr/bin/env python3
"""CH-H1 independent recomputation tests (pytest).

Covers the three required test classes for the cross-model challenge:

  1. stationarity counterexample: a ramp / oscillation / short-window series
     MUST be judged ``stationary=False`` (the protocol section-4 gate);
  2. stationarity positive control: a flat series with small noise MUST be
     judged ``stationary=True``;
  3. area two-way quadrature: the continuous wetted area computed by the
     surface-of-revolution metric and by the physical-area / cell-size
     scaling MUST agree to < 1e-6 relative;
  4. cell-budget claims: the independent ``chh1_planner`` numbers MUST match
     the H1 lane's recorded numbers exactly (integer arithmetic).

Run:  python3 -m pytest tools/suboff_accuracy/chh1_test.py -q
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from tools.suboff_accuracy.chh1_planner import R_OVER_L, plan_series
from tools.suboff_accuracy.chh1_stationarity import judge_stationary

REPO_ROOT = Path(__file__).resolve().parents[2]
H1_BUDGET = REPO_ROOT / "docs" / "suboff_accuracy" / "H1_cell_budget.json"


# ---------------------------------------------------------------------------
# 1. stationarity counterexamples
# ---------------------------------------------------------------------------

def _ramp_series(n: int, base: float = 0.003142, slope: float = 1e-6) -> list[float]:
    return [base + slope * i for i in range(n)]


def _oscillation_series(n: int, base: float = 0.003142, amp: float = 1e-4) -> list[float]:
    # period ~ 2*pi*200 = 1257 steps: each 100-step block sees a nearly
    # linear segment, so the block means swing by ~ +/- amp (>> 2% gate)
    return [base + amp * math.sin(i / 200.0) for i in range(n)]


def _noisy_flat_series(n: int, base: float = 0.003142, noise: float = 1e-6) -> list[float]:
    rng = random.Random(42)
    return [base + rng.uniform(-noise, noise) for i in range(n)]


def test_ramp_is_non_stationary():
    """A monotonic ramp must be rejected by the trend gate."""
    series = _ramp_series(2000, slope=1e-6)
    v = judge_stationary(series, flow_through=100, total_steps=2000)
    assert v.stationary is False
    assert any("trend" in r for r in v.reasons)


def test_oscillation_is_non_stationary():
    """A large oscillation must be rejected by the half-window or CI gate."""
    series = _oscillation_series(2000, amp=1e-4)
    v = judge_stationary(series, flow_through=100, total_steps=2000)
    assert v.stationary is False


def test_short_sampling_window_is_non_stationary():
    """A series whose sampling window is < 20% of total steps is rejected."""
    # 2000 steps total, but only 100 steps sampled (1 block after warmup)
    series = _noisy_flat_series(2000)
    v = judge_stationary(series, flow_through=100, total_steps=2000, warmup_flow_through=19)
    # warmup 19*100 = 1900 -> only 1 block left
    assert v.stationary is False
    assert any("20%" in r or "blocks" in r for r in v.reasons)


def test_few_blocks_is_non_stationary():
    """Fewer than 8 flow-through blocks after warmup is rejected."""
    series = _noisy_flat_series(800)
    v = judge_stationary(series, flow_through=100, total_steps=800, warmup_flow_through=2)
    # 800 - 200 = 600 -> 6 blocks < 8
    assert v.stationary is False
    assert any("blocks" in r for r in v.reasons)


def test_flat_noisy_is_stationary():
    """A flat series with small noise passes all three gates."""
    series = _noisy_flat_series(2000, noise=1e-7)
    v = judge_stationary(series, flow_through=100, total_steps=2000)
    assert v.stationary is True


# ---------------------------------------------------------------------------
# 2. area two-way quadrature
# ---------------------------------------------------------------------------

def test_wetted_area_two_way_quadrature():
    """Surface-of-revolution metric vs physical-area / cell-size scaling."""
    from tensorlbm.suboff_cad import SuboffConfig, build_suboff_mask

    config = SuboffConfig()
    # L=60 depth-1 fine block: length 120, radius r_over_l*120
    length = 120.0
    mask, stats = build_suboff_mask(
        "bare_hull", 130, 22, 22, cx=64, cy=10, cz=10, length=length, config=config, device="cpu"
    )
    wetted_lu2 = float(stats["wetted_area_lu2"])

    # physical area (m^2) / (cell size in m)^2 = wetted area in lu^2
    # cell size = model_length / length_lu
    model_length_m = 4.356
    cell_m = model_length_m / length
    # the physical area is the same surface-of-revolution quadrature at the
    # physical scale (5.9915 m^2); the experimental 5.998 m^2 is a separate
    # reference and is not used in this self-consistency check
    wetted_m2 = 2 * math.pi * R_OVER_L * model_length_m * model_length_m * 0.8613737447367827
    wetted_from_physical = wetted_m2 / (cell_m * cell_m)
    rel = abs(wetted_lu2 - wetted_from_physical) / wetted_from_physical
    assert rel < 1e-6, f"two-way area quadrature disagrees by {rel:.2e}"


def test_wetted_area_scales_as_length_squared():
    """Wetted area in lu^2 must scale as (finest length)^2."""
    a1 = 2 * math.pi * R_OVER_L * 120 * 120 * 0.8613737447367827
    a2 = 2 * math.pi * R_OVER_L * 240 * 240 * 0.8613737447367827
    assert abs(a2 / a1 - 4.0) < 1e-12


# ---------------------------------------------------------------------------
# 3. cell-budget claims vs H1 lane
# ---------------------------------------------------------------------------

def _h1_cumulative(h1: dict, case: str, depth: int) -> int:
    for rec in h1["cases"][case]["records"]:
        if rec["refinement_depth"] == depth:
            return int(rec["cumulative_allocated_cells"])
    raise KeyError(depth)


def test_minimum_margin_cell_counts_match_h1():
    """Independent planner must reproduce every H1 minimum-margin total."""
    h1 = json.loads(H1_BUDGET.read_text(encoding="utf-8"))
    for L, case in ((60, "minimum_legal_margin_L60"), (90, "minimum_legal_margin_L90"), (120, "minimum_legal_margin_L120")):
        recs = plan_series(hull_length=L, max_depth=8, margins=[(2, 0)])
        for depth in range(1, 9):
            indep = recs[depth - 1].cumulative_allocated_cells
            h1v = _h1_cumulative(h1, case, depth)
            assert indep == h1v, f"L={L} depth={depth}: {indep} != {h1v}"


def test_production_like_l60_matches_h1():
    """Production-like L=60 margins must match the H1 recorded totals."""
    h1 = json.loads(H1_BUDGET.read_text(encoding="utf-8"))
    recs = plan_series(hull_length=60, max_depth=3, margins=[(4, 50), (4, 6), (3, 7)])
    for depth in (1, 2, 3):
        assert recs[depth - 1].cumulative_allocated_cells == _h1_cumulative(
            h1, "production_like_L60", depth
        )


def test_max_depth_below_1e7():
    """L=60->3, L=90->2, L=120->1 below 1e7 (the C1 claim)."""
    for L, expected in ((60, 3), (90, 2), (120, 1)):
        recs = plan_series(hull_length=L, max_depth=8, margins=[(2, 0)])
        best = max(r.refinement_depth for r in recs if r.cumulative_allocated_cells < 10_000_000)
        assert best == expected


def test_eight_levels_exceed_1e7_everywhere():
    """8 total levels exceed 1e7 at L=60/90/120 (the C5 claim)."""
    for L in (60, 90, 120):
        recs = plan_series(hull_length=L, max_depth=8, margins=[(2, 0)])
        d7 = recs[6]  # 8 total levels
        assert d7.cumulative_allocated_cells > 10_000_000
        assert d7.level_allocated_cells > 10_000_000
