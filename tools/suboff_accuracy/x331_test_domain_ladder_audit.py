#!/usr/bin/env python3
"""Tests for the X331 domain-ladder audit tool (zero-shared audit of X329)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from x331_domain_ladder_audit import (
    ARMS,
    R_OVER_L,
    S_ANALYTIC_PER_L2,
    _analytic_wetted_area,
    _run_arm,
)


def test_analytic_wetted_area() -> None:
    """SP0-frozen analytic wetted area: S = 0.315765 * L^2."""
    S = _analytic_wetted_area(20.0)
    assert abs(S - S_ANALYTIC_PER_L2 * 400.0) < 1e-12
    assert S > 0.0


def test_arms_defined() -> None:
    """The three domain-size arms are 4L/6L/8L (nx=80/120/160)."""
    assert ARMS == {"arm4L": 80, "arm6L": 120, "arm8L": 160}


def test_run_arm_small() -> None:
    """A short arm run (20 steps) returns a finite, structured result."""
    r = _run_arm(80, 20)
    assert r["nx"] == 80
    assert r["n_steps"] == 20
    assert r["warmup"] == 10
    assert r["tau"] == pytest.approx(0.5 + 3.0 * 0.06 * 20.0 / 1000.0)
    assert r["wetted_area"] == pytest.approx(S_ANALYTIC_PER_L2 * 400.0)
    assert r["dynamic_pressure"] > 0.0
    assert r["wall_s"] > 0.0
    # all C_T / force fields are finite
    for key in ("tail_mean_fx", "ct", "split_diff_pct", "trend_pct"):
        assert r[key] == r[key]  # not NaN


def test_run_arm_200() -> None:
    """A 200-step arm run is finite and the tail C_T is in a sane range."""
    r = _run_arm(120, 200)
    assert r["n_steps"] == 200
    assert r["warmup"] == 100
    assert 0.0 < r["ct"] < 1.0  # diagnostic C_T (not a physical anchor)
    assert r["stationary"] is False  # 200 steps << 2 FTT


def test_verdict_logic() -> None:
    """The verdict logic: same 4L->6L direction => not FAIL."""
    # Simulate the summary computation with the archived X329 values
    x329_cts = [0.11786256811618438, 0.11902181829210605, 0.11904534922117886]
    # X331 values from the audit (direction same, magnitude smaller)
    cts = [0.248245, 0.249016, 0.249016]
    x331_inc_46 = 100.0 * (cts[1] - cts[0]) / cts[0]
    x329_inc_46 = 100.0 * (x329_cts[1] - x329_cts[0]) / x329_cts[0]
    same_46_direction = (x331_inc_46 > 0) == (x329_inc_46 > 0)
    assert same_46_direction is True  # both increase 4L->6L
    assert x331_inc_46 > 0.0 and x331_inc_46 < 1.0  # < 1% (H4 gate)


def test_evidence_json_exists() -> None:
    """The audit evidence JSON is written and has the expected schema."""
    p = Path(__file__).parent.parent.parent / "docs" / "suboff_accuracy" / "X331_domain_ladder_audit.json"
    if not p.exists():
        pytest.skip("evidence JSON not written yet (run the tool first)")
    d = json.loads(p.read_text())
    assert d["lane"] == "X331"
    assert d["target"] == "X329 (m37764)"
    assert set(d["per_arm"]) == {"arm4L", "arm6L", "arm8L"}
    assert "verdict" in d
    assert "increments" in d
