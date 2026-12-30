"""Tests for X06 steady-state judgment tool."""

import numpy as np
import pytest

from tools.suboff_accuracy.x06_steady_state import check_steady_state


def _make_stationary_series(n=200, base=0.003, noise=1e-5):
    """Generate a stationary C_T time series."""
    np.random.seed(42)
    return base + np.random.normal(0, noise, n)


def _make_trending_series(n=200, base=0.003, slope=1e-6):
    """Generate a trending C_T time series."""
    np.random.seed(42)
    x = np.arange(n)
    return base + slope * x + np.random.normal(0, 1e-5, n)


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
    assert res["is_stationary"] is True
    assert res["warmup_ok"] is True
    assert res["half_diff_pct"] <= 2.0
    assert res["ci95_pct"] <= 1.0


def test_stationary_longer():
    ct = _make_stationary_series(400, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=400, flow_through=50)
    assert res["is_stationary"] is True


def test_stationary_small_window():
    ct = _make_stationary_series(100, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=100, flow_through=20, window_frac=0.2)
    assert res["is_stationary"] is True


# --- Negative cases ---


def test_insufficient_warmup():
    ct = _make_stationary_series(50, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=50, flow_through=50)
    assert res["is_stationary"] is False
    assert res["warmup_ok"] is False
    assert "Warmup insufficient" in res["reason"]


def test_half_diff_too_large():
    ct = np.full(200, 0.003)
    # The default observed window is [100, 140).
    ct[120:140] += 0.0002
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] is False
    assert res["half_diff_pct"] > 2.0


def test_ci95_too_large():
    ct = _make_nonstationary_ci(200, base=0.003, block_var=1e-4)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] is False
    assert res["ci95_pct"] > 1.0


def test_trend_too_large():
    ct = _make_trending_series(200, base=0.003, slope=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] is False
    assert res["trend_ok"] is False


def test_length_mismatch():
    ct = _make_stationary_series(190, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] is False
    assert "length mismatch" in res["reason"]


def test_zero_mean():
    ct = np.zeros(200)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] is True


def test_small_sample():
    ct = _make_stationary_series(10, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=10, flow_through=2)
    assert res["is_stationary"] is False
    assert "Sample window too small" in res["reason"]


# --- Boundary cases ---


def test_exactly_2pct_half_diff():
    """Half diff exactly at threshold should pass."""
    ct = np.full(200, 100.0 / 32768)
    # The sampled half means are 99 and 101 in the same binary scale.
    ct[100:140] = np.repeat([100.5, 97.5, 102.5, 99.5], 10) / 32768
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["half_diff_pct"] == pytest.approx(2.0, abs=1e-9)
    assert res["is_stationary"] is True


def test_exactly_1pct_ci():
    """CI95 exactly at threshold should pass."""
    base = 0.003
    n_blocks = 20
    first_half = np.tile([1.0, -1.0], n_blocks // 4)
    offsets = np.concatenate([first_half, first_half[::-1]])
    # Symmetric block means make both the half-window difference and trend zero.
    amplitude = base * 0.01 * np.sqrt(n_blocks - 1) / 2.306 * (1 - 1e-8)
    ct = np.full(200, base)
    ct[100:140] = np.repeat(base + amplitude * offsets, 2)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["n_blocks"] == n_blocks
    assert res["ci95_pct"] == pytest.approx(1.0, abs=1e-7)
    assert res["is_stationary"] is True


def test_custom_window_frac():
    ct = _make_stationary_series(200, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50, window_frac=0.3)
    assert res["is_stationary"] is True
    assert res["sample_start"] == 100
    assert res["sample_end"] == 160


def test_multiple_flow_throughs():
    ct = _make_stationary_series(500, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=500, flow_through=100)
    assert res["is_stationary"] is True
    assert res["warmup_steps"] == 200


def test_return_keys():
    ct = _make_stationary_series(200, base=0.003, noise=1e-5)
    res = check_steady_state(ct, steps=200, flow_through=50)
    expected_keys = {
        "is_stationary",
        "reason",
        "warmup_ok",
        "half_diff_pct",
        "ci95_pct",
        "trend_ok",
        "warmup_steps",
        "sample_start",
        "sample_end",
        "n_blocks",
        "ci95_lower",
        "ci95_upper",
    }
    assert set(res.keys()) == expected_keys


def test_negative_ct_mean():
    ct = np.full(200, -0.003) + np.random.normal(0, 1e-5, 200)
    res = check_steady_state(ct, steps=200, flow_through=50)
    assert res["is_stationary"] is True
    assert res["half_diff_pct"] >= 0


def test_trend_boundary():
    """Trend exactly at 1% should pass."""
    base = 0.003
    n = 200
    slope = 0.01 * base / n  # slope * n / base = 0.01 -> 1%
    ct = base + slope * np.arange(n) + np.random.normal(0, 1e-6, n)
    res = check_steady_state(ct, steps=n, flow_through=50)
    assert res["trend_ok"] is True
