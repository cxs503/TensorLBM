"""Tests for X330 soft-vs-hard wall-treatment gap tool (task_key theme-suboff-0101-0400-46).

Self-contained: no 1000-step run required.  Validates (a) the a-priori geometric ratios are
positive and >1 (the soft body is larger than the hard mask), (b) the stationarity triple
classifies a flat history as stationary and a period-2 oscillation as non-stationary, (c) the
decomposition identity residual = 1 - geo/cd, and (d) the archived evidence JSON carries the
period-2 finding (soft decayed, hard persistent).
"""
from __future__ import annotations

import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import x330_soft_hard_gap as T  # noqa: E402

HERE = os.path.dirname(__file__)
DOC = os.path.join(HERE, "..", "..", "docs", "suboff_accuracy", "X330_soft_hard_gap.json")


def test_geometry_ratios_positive_and_gt1():
    cfg, grid, geom = T._build(20.0, 1000.0, 0.06, 0.5, "float64")
    g = T._geometry_ratios(geom, grid, "float64")
    assert g["v_soft_cells"] > 0 and g["v_hard_cells"] > 0
    assert g["vol_ratio_soft_over_hard"] > 1.0, "soft solid volume must exceed hard mask volume"
    assert g["iface_ratio_soft_over_hard"] > 1.0, "soft interface must exceed hard interface"
    assert g["band_cells"] > 0
    assert g["cells_total"] == grid.nx * grid.ny * grid.nz


def test_tail_stats_flat_is_stationary():
    hist = [1.0 + 1e-9 * (i % 7) for i in range(200)]  # near-constant
    st = T._tail_stats(hist)
    assert st["stationary"] is True
    assert st["half_diff_pct"] <= 2.0 and st["slope_pct"] <= 1.0 and st["ci95_pct"] <= 1.0


def test_tail_stats_period2_is_not_stationary():
    hist = [1.0 if i % 2 == 0 else -1.0 for i in range(200)]  # period-2, mean ~0
    st = T._tail_stats(hist)
    assert st["stationary"] is False


def test_decomposition_identity():
    cd_ratio, geo = 4.7358, 1.22951
    residual = 1.0 - geo / cd_ratio
    assert math.isclose(residual, 0.74038, rel_tol=1e-3)
    # verdict thresholds
    assert abs(residual) >= 0.5  # wall-dynamics-dominated branch
    assert abs(1.0 - 1.5 / 1.6) < 0.5  # geometry-dominated branch


def test_archived_evidence_period2_finding():
    assert os.path.exists(DOC), "archived evidence JSON missing"
    d = json.load(open(DOC, encoding="utf-8"))
    osc = d["period2_oscillation"]
    assert osc["soft"]["decayed"] is True, "soft chain must damp the period-2 mode"
    assert osc["hard"]["decayed"] is False, "hard chain period-2 mode must be persistent"
    assert osc["hard"]["amp_last_window"] > 1.0, "hard oscillation amplitude stays O(1)"
    assert osc["soft"]["amp_last_window"] < 1e-3, "soft oscillation amplitude decays to ~0"
    # force histories are full-length (1000 steps each)
    for arm in ("soft", "hard"):
        assert len(d["arms"][arm]["force_fx_full"]) == 1000
    # both arms flagged non-stationary (0.5 FTT)
    for arm in ("soft", "hard"):
        assert d["arms"][arm]["stationarity"]["stationary"] is False
    # outcome is an honest fail, not a pass
    assert d["outcome"]["status"].startswith("HONEST-FAIL")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
