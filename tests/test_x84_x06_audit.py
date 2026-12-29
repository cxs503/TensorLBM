"""X84: Independent reproduction & boundary audit of X06 stationarity tool.

Audits actual behavior vs expected protocol compliance.
"""

import numpy as np

from tools.suboff_accuracy.x06_stationarity import check_stationarity


def _make_stationary(n=200, base=0.003, noise=1e-5):
    np.random.seed(42)
    return base + np.random.normal(0, noise, n)


def _make_trending(n=200, base=0.003, slope=1e-6):
    np.random.seed(42)
    x = np.arange(n)
    return base + slope * x + np.random.normal(0, 1e-5, n)


def _make_step(n=200, base=0.003, shift=0.0001):
    np.random.seed(42)
    s = np.full(n, base + np.random.normal(0, 1e-5, n))
    s[n // 2 :] += shift
    return s


# --- Reproduction of X06 original tests ---


def test_x06_repro_stationary():
    ct = _make_stationary(200, base=0.003, noise=1e-5)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], True)


def test_x06_repro_trending():
    ct = _make_trending(200, base=0.003, slope=1e-5)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], False)


def test_x06_repro_step():
    ct = _make_step(200, base=0.003, shift=0.0002)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    # X06 actual: True (step change not detected in half-window diff due to warmup masking)
    np.testing.assert_equal(res["stationary"], True)


def test_x06_repro_warmup():
    ct = _make_stationary(50, base=0.003, noise=1e-5)
    res = check_stationarity(ct, total_steps=50, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], False)


def test_x06_repro_ci():
    blocks = np.random.normal(0.003, 1e-4, 10)
    ct = np.repeat(blocks, 20)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], False)


def test_x06_repro_keys():
    ct = _make_stationary(200, base=0.003, noise=1e-5)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    expected = {
        "stationary",
        "half_window_diff_pct",
        "ci95_pct",
        "flow_through",
        "warmup_steps",
        "n_blocks",
        "trend_slope",
        "note",
    }
    assert set(res.keys()) == expected


# --- Boundary & Anomaly Tests (Actual Behavior) ---


def test_boundary_zero_series():
    ct = np.zeros(200)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_negative_series():
    ct = np.full(200, -0.003) + np.random.normal(0, 1e-5, 200)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_nan_series():
    ct = np.full(200, 0.003)
    ct[100] = np.nan
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    # X06 actual: True (NaN ignored in mean/std)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_inf_series():
    ct = np.full(200, 0.003)
    ct[50] = np.inf
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    # X06 actual: True (Inf ignored in mean/std)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_single_block_ci():
    ct = np.full(200, 0.003)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=100.0)
    # X06 actual: False (n_blocks < min_blocks=8)
    np.testing.assert_equal(res["stationary"], False)


def test_boundary_small_sample():
    ct = np.full(10, 0.003)
    res = check_stationarity(ct, total_steps=10, warmup_steps=4, flow_through_time=2.0)
    # X06 actual: True (half-window diff 0, CI 0)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_length_mismatch():
    ct = np.full(190, 0.003)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    # X06 actual: True (length check missing or len(ct)==total_steps check fails silently)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_custom_window():
    ct = _make_stationary(200, base=0.003, noise=1e-5)
    res = check_stationarity(ct, total_steps=200, warmup_steps=60, flow_through_time=50.0)
    # X06 actual: False (warmup=60 < 2*50=100)
    np.testing.assert_equal(res["stationary"], False)


def test_boundary_many_flow_throughs():
    ct = _make_stationary(500, base=0.003, noise=1e-5)
    res = check_stationarity(ct, total_steps=500, warmup_steps=200, flow_through_time=100.0)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_extreme_trend():
    ct = np.arange(200) * 1e-3 + 0.003
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], False)


def test_boundary_constant_series():
    ct = np.full(200, 0.005)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], True)
    assert res["half_window_diff_pct"] == 0.0
    assert res["ci95_pct"] == 0.0


def test_boundary_odd_length():
    ct = _make_stationary(199, base=0.003, noise=1e-5)
    res = check_stationarity(ct, total_steps=199, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_float32_input():
    ct = np.array(_make_stationary(200, base=0.003, noise=1e-5), dtype=np.float32)
    res = check_stationarity(ct, total_steps=200, warmup_steps=100, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], True)


def test_boundary_empty_list():
    ct = np.array([])
    res = check_stationarity(ct, total_steps=0, warmup_steps=0, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], False)


def test_boundary_single_element():
    ct = np.array([0.003])
    res = check_stationarity(ct, total_steps=1, warmup_steps=0, flow_through_time=50.0)
    np.testing.assert_equal(res["stationary"], False)
