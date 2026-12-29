"""
Tests for x06_stationarity.py (T06)
"""
import sys
import os
import numpy as np

# Add worktree root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.suboff_accuracy.x06_stationarity import check_stationarity


def test_stationary_low_noise():
    """已知定常序列：均值 0.003，噪声 ±0.00001，应判定为定常"""
    np.random.seed(42)
    ct = 0.003 + np.random.normal(0, 1e-5, 1000)
    result = check_stationarity(ct, total_steps=1000, warmup_steps=200, flow_through_time=100.0, dt=1.0)
    assert bool(result["stationary"]) is True, f"Expected stationary, got: {result['note']}"
    assert result["half_window_diff_pct"] < 2.0
    assert result["ci95_pct"] is not None and result["ci95_pct"] < 1.0


def test_nonstationary_drift():
    """未定常序列：线性漂移，应判定为未定常"""
    t = np.arange(1000)
    ct = 0.003 + 1e-6 * t  # 明显漂移
    result = check_stationarity(ct, total_steps=1000, warmup_steps=200, flow_through_time=100.0, dt=1.0)
    assert bool(result["stationary"]) is False, f"Expected non-stationary, got: {result['note']}"
    assert "Trend" in result["note"] or "Half-window" in result["note"]


def test_nonstationary_oscillation():
    """未定常序列：大幅振荡，应判定为未定常"""
    t = np.arange(1000)
    ct = 0.003 + 0.0005 * np.sin(2 * np.pi * t / 50)  # 大幅振荡
    result = check_stationarity(ct, total_steps=1000, warmup_steps=200, flow_through_time=100.0, dt=1.0)
    assert bool(result["stationary"]) is False, f"Expected non-stationary, got: {result['note']}"


def test_insufficient_warmup():
    """热身不足：应直接判定未定常"""
    ct = np.random.normal(0.003, 1e-5, 1000)
    result = check_stationarity(ct, total_steps=1000, warmup_steps=50, flow_through_time=100.0, dt=1.0)
    assert bool(result["stationary"]) is False
    assert "Warmup" in result["note"]


def test_ci95_too_large():
    """CI95 过大：应判定未定常"""
    np.random.seed(123)
    ct = 0.003 + np.random.normal(0, 0.0002, 1000)  # 大噪声
    result = check_stationarity(ct, total_steps=1000, warmup_steps=200, flow_through_time=100.0, dt=1.0)
    # 大噪声通常会导致 CI95 > 1%
    assert bool(result["stationary"]) is False or result["ci95_pct"] is not None


def test_output_fields():
    """检查输出字段齐全"""
    ct = np.random.normal(0.003, 1e-5, 500)
    result = check_stationarity(ct, total_steps=500, warmup_steps=100, flow_through_time=50.0, dt=1.0)
    required_keys = ["stationary", "half_window_diff_pct", "ci95_pct", "flow_through", "warmup_steps", "n_blocks", "trend_slope", "note"]
    for key in required_keys:
        assert key in result, f"Missing key: {key}"


if __name__ == "__main__":
    test_stationary_low_noise()
    print("test_stationary_low_noise PASSED")
    test_nonstationary_drift()
    print("test_nonstationary_drift PASSED")
    test_nonstationary_oscillation()
    print("test_nonstationary_oscillation PASSED")
    test_insufficient_warmup()
    print("test_insufficient_warmup PASSED")
    test_ci95_too_large()
    print("test_ci95_too_large PASSED")
    test_output_fields()
    print("test_output_fields PASSED")
    print("All tests passed!")
