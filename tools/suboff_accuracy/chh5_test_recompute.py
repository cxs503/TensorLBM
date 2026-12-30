"""Focused invariant tests for the independent CH-H5 recomputation tools."""

from __future__ import annotations

import math

import pytest

from tools.suboff_accuracy.chh5_recompute import (
    assess_stationarity,
    fit_intercept_power,
    fit_loglog,
    paired_delta,
)


def test_constant_history_is_stationary() -> None:
    report = assess_stationarity([0.08] * 160, block_size=20)
    assert report["stationary"] is True
    assert report["block_count"] == 8
    assert report["half_window_mean_difference_pct"] == pytest.approx(0.0)
    assert report["linear_trend_pct"] == pytest.approx(0.0)
    assert report["ci95_half_width_pct"] == pytest.approx(0.0)


def test_monotonic_history_is_not_stationary() -> None:
    samples = [0.08 + 0.0001 * index for index in range(160)]
    report = assess_stationarity(samples, block_size=20)
    assert report["finite"] is True
    assert report["block_count"] == 8
    assert report["half_window_mean_difference_pct"] > 2.0
    assert report["linear_trend_pct"] > 1.0
    assert report["stationary"] is False


def test_nonfinite_history_fails_closed() -> None:
    report = assess_stationarity([0.08] * 159 + [math.nan], block_size=20)
    assert report["finite"] is False
    assert report["stationary"] is False
    assert report["ci95_half_width_pct"] is None


def test_insufficient_blocks_fails_closed_even_with_tiny_scatter() -> None:
    report = assess_stationarity([0.08] * 100, block_size=20)
    assert report["block_count"] == 5
    assert report["sufficiently_sampled"] is False
    assert report["stationary"] is False


def test_loglog_recovers_inverse_length_law() -> None:
    points = [{"L": float(length), "delta_rel": 0.12 * 60.0 / length} for length in (60, 90, 120)]
    fit = fit_loglog(points)
    assert fit["slope"] == pytest.approx(-1.0, abs=1.0e-12)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1.0e-12)
    assert fit["critical_L_at_2pct"] == pytest.approx(360.0, rel=1.0e-12)
    assert fit["slope_ci95"][0] <= -1.0 <= fit["slope_ci95"][1]


def test_three_point_leave_one_out_returns_interval_not_single_point() -> None:
    points = [
        {"L": 60.0, "delta_rel": 0.010},
        {"L": 90.0, "delta_rel": 0.018},
        {"L": 120.0, "delta_rel": 0.012},
    ]
    fit = fit_loglog(points)
    assert len(fit["leave_one_out"]) == 3
    interval = fit["leave_one_out_slope_interval"]
    assert isinstance(interval, list) and len(interval) == 2
    assert interval[0] <= interval[1]
    assert interval[1] > interval[0]


def test_intercept_power_recovers_synthetic_asymptotic_law() -> None:
    points = [{"L": float(length), "delta_rel": 0.005 + 0.6 / length} for length in (60, 90, 120)]
    fit = fit_intercept_power(points)
    assert fit["p"] == pytest.approx(-1.0, abs=2.0e-3)
    assert fit["a"] == pytest.approx(0.005, abs=1.0e-6)
    assert fit["b"] * fit["L0"] == pytest.approx(0.6, abs=1.0e-4)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1.0e-10)


def test_paired_delta_preserves_sign_flip() -> None:
    positive = paired_delta(0.07784144524314614, 0.0776920045093384)
    negative = paired_delta(0.07498113994550824, 0.07553427701923685)
    assert positive["delta_signed_rel"] > 0.0
    assert negative["delta_signed_rel"] < 0.0
    assert negative["delta_rel"] == pytest.approx(abs(negative["delta_signed_rel"]))
