"""Tests for X06 steady-state judgment tool."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from suboff_accuracy.x06_steady_state import check_steady_state


def _make_stationary_series(n=200, base=0.003, noise=1e-5):
    """Generate a stationary C_T time series."""
    np.random.seed(42)
    return base + np.random.normal(0, noise, n)


def _make_trending_series(n=200, base=0.003, slope=1e-6):
    """Generate a trending C_T time series."""
    np.random.seed(42)
    x = np.arange(n)
    return base + slope * x + np.random.normal(0, 1e-5, n)


def _make_nonstationary_half(n=200, base=0.003, shift=0.0001):
    """Generate a series with a step change in the second half."""
    np.random.seed(42)
    s = np.full(n, base + np.random.normal(0, 1e-5, n))
    s[n // 2:] += shift
    return s


def _make_nonstationary_ci(n=200, base=0.003, block_var=1e-4):
    """Generate a series with high block-to-block variance."""
    np.random.seed(42)
    blocks = np.random.normal(base, block_var, 10)
    s = np.repeat(blocks, 20)
    return s


# --- Positive cases ---

def test_stationary_basic():
    ct = _make_stationary_series(200, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] == True
    assert res["warmup_ok"] == True
    assert res["half_diff_pct"] <= 2.0
    assert res["ci95_pct"] <= 1.0


def test_stationary_longer():
    ct = _make_stationary_series(400, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=400, flow_through=50)
    assert res["is_stationary"] == True


def test_stationary_small_window():
    ct = _make_stationary_series(100, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=100, flow_through=20, window_frac=0.2)
    assert res["is_stationary"] == True


# --- Negative cases ---

def test_insufficient_warmup():
    ct = _make_stationary_series(50, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=50, flow_through=50)
    assert res["is_stationary"] == False
    assert res["warmup_ok"] == False
    assert "Warmup insufficient" in res["reason"]


def test_half_diff_too_large():
    ct = _make_nonstationary_half(200, base=0.003, shift=0.0002)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] == False
    assert res["half_diff_pct"] > 2.0


def test_ci95_too_large():
    ct = _make_nonstationary_ci(200, base=0.003, block_var=1e-4)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] == False
    assert res["ci95_pct"] > 1.0


def test_trend_too_large():
    ct = _make_trending_series(200, base=0.003, slope=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] == False
    assert res["trend_ok"] == False


def test_length_mismatch():
    ct = _make_stationary_series(190, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] == False
    assert "length mismatch" in res["reason"]


def test_zero_mean():
    ct = np.zeros(200)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] == True


def test_small_sample():
    ct = _make_stationary_series(10, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=10, flow_through=2)
    assert res["is_stationary"] == False
    assert "Sample window too small" in res["reason"]


# --- Boundary cases ---

def test_exactly_2pct_half_diff():
    """Half diff exactly at threshold should pass."""
    ct = np.full(200, 0.003)
    ct[100:] += 0.00006  # diff = 0.00006, mean=0.003 -> 2.0%
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["half_diff_pct"] == pytest.approx(2.0, abs=1e-9)
    assert res["is_stationary"] == True


def test_exactly_1pct_ci():
    """CI95 exactly at threshold should pass."""
    base = 0.003
    n_blocks = 8
    block_vals = np.full(n_blocks, base)
    std = 3.68e-5
    blocks = base + np.random.normal(0, std, n_blocks)
    ct = np.repeat(blocks, 25)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["ci95_pct"] == pytest.approx(1.0, abs=0.05)
    assert res["is_stationary"] == True


def test_custom_window_frac():
    ct = _make_stationary_series(200, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50, window_frac=0.3)
    assert res["is_stationary"] == True
    assert res["sample_start"] == 100
    assert res["sample_end"] == 160


def test_multiple_flow_throughs():
    ct = _make_stationary_series(500, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=500, flow_through=100)
    assert res["is_stationary"] == True
    assert res["warmup_steps"] == 200


def test_return_keys():
    ct = _make_stationary_series(200, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50)
    expected_keys = {
        "is_stationary", "reason", "warmup_ok", "half_diff_pct",
        "ci95_pct", "trend_ok", "warmup_steps", "sample_start",
        "sample_end", "n_blocks", "ci95_lower", "ci95_upper"
    }
    assert set(res.keys()) == expected_keys


def test_negative_ct_mean():
    ct = np.full(200, -0.003) + np.random.normal(0, 1e-5, 200)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] == True
    assert res["half_diff_pct"] >= 0


def test_trend_boundary():
    """Trend exactly at 1% should pass."""
    base = 0.003
    n = 200
    slope = 0.01 * base / n  # slope * n / base = 0.01 -> 1%
    ct = base + slope * np.arange(n) + np.random.normal(0, 1e-6, n)
    res = check_steady_state(ct, steps=n, flow_through=50)
    assert res["trend_ok"] == True
