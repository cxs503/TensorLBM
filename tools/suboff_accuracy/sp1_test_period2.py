"""Unit tests for the SP1 period-2 field diagnostics (numpy only)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import sp1_period2 as p2  # noqa: E402


def _noise(n, seed, scale):
    return np.random.default_rng(seed).normal(0.0, scale, size=n)


# --------------------------------------------------------------------------
# scalar histories: three counterexample classes
# --------------------------------------------------------------------------
def test_pure_period2_detected():
    t = np.arange(400)
    x = 1.0 + 0.02 * (-1.0) ** t + _noise(400, 1, 1e-6)
    rep = p2.classify(x)
    assert rep["label"] == "period2"
    assert "odd_even_rel" in rep["gate_trips"]
    assert "nyquist_peak" in rep["gate_trips"]
    # peak-to-peak amplitude of the alternation is 2a = 0.04 (sign: pairs are
    # (even, odd) and the even samples carry +a)
    assert rep["odd_even"]["mean_odd_even_difference"] == pytest.approx(-0.04, abs=1e-4)
    assert rep["nyquist"]["nyquist_amp_rel"] == pytest.approx(0.02, rel=1e-3)
    assert rep["odd_even"]["coherence"] > 0.99
    assert rep["nyquist"]["dominant_is_nyquist"] is True
    assert rep["nyquist"]["dominant_period_steps"] == pytest.approx(2.0)
    assert rep["nyquist"]["nyquist_fraction"] > 0.99


def test_period2_phase_independent():
    t = np.arange(301)
    x = 5.0 - 0.03 * (-1.0) ** t  # opposite phase, odd length
    rep = p2.classify(x)
    assert rep["label"] == "period2"
    assert abs(rep["odd_even"]["mean_odd_even_difference"]) == pytest.approx(0.06, abs=1e-9)


def test_period2_below_gate_is_stationary():
    t = np.arange(600)
    x = 1.0 + 1e-6 * (-1.0) ** t + _noise(600, 2, 1e-7)
    rep = p2.classify(x)
    assert rep["label"] == "stationary"
    assert rep["gate_trips"] == []


def test_smooth_converging_not_period2():
    t = np.arange(600)
    x = 2.0 + 0.5 * np.exp(-t / 120.0) + _noise(600, 3, 1e-6)
    rep = p2.classify(x)
    assert rep["label"] != "period2"
    assert rep["gate_trips"] == []
    assert rep["label"] == "transient"
    assert rep["nyquist"]["nyquist_fraction"] < 1e-3
    assert rep["odd_even"]["odd_even_rel"] < 1e-3


def test_nonstationary_slow_oscillation_not_period2():
    t = np.arange(800)
    x = 1.0 + 0.1 * np.sin(2.0 * math.pi * t / 37.0) + 2e-4 * t + _noise(800, 4, 1e-5)
    rep = p2.classify(x)
    assert rep["label"] != "period2"
    assert rep["gate_trips"] == []
    assert rep["nyquist"]["dominant_period_steps"] == pytest.approx(37.0, abs=1.0)
    assert rep["nyquist"]["nyquist_fraction"] < 1e-3


def test_period4_flagged_but_not_labelled_period2():
    t = np.arange(400)
    x = 1.0 + 0.02 * np.cos(math.pi * t / 2.0)  # period 4 steps
    rep = p2.classify(x)
    assert rep["label"] == "grid_scale_oscillation"
    assert rep["nyquist"]["dominant_period_steps"] == pytest.approx(4.0)
    assert rep["gate_trips"] == ["short_period_peak"]
    assert "odd_even_rel" not in rep["gate_trips"]


def test_period4_with_period2_component_is_not_labelled_period2():
    t = np.arange(400)
    x = 1.0 + 0.005 * (-1.0) ** t + 0.02 * np.cos(math.pi * t / 2.0)
    rep = p2.classify(x)
    assert rep["label"] == "grid_scale_oscillation"
    assert "odd_even_rel" in rep["gate_trips"]
    assert rep["nyquist"]["dominant_is_nyquist"] is False


def test_sub_nyquist_oscillation_label():
    # period-2 component hidden under a stronger period-3 oscillation:
    # odd/even offset trips, dominant bin is period 3, Nyquist share tiny
    t = np.arange(600)
    x = 1.0 + 0.004 * (-1.0) ** t + 0.05 * np.cos(2.0 * math.pi * t / 3.0)
    rep = p2.classify(x)
    assert "odd_even_rel" in rep["gate_trips"]
    assert "nyquist_peak" not in rep["gate_trips"]
    assert rep["nyquist"]["dominant_is_nyquist"] is False
    assert rep["label"] in ("sub_nyquist_oscillation", "grid_scale_oscillation")


def test_stationary_noise_is_stationary():
    x = 3.0 + _noise(1000, 5, 1e-4)
    rep = p2.classify(x)
    assert rep["label"] == "stationary"


def test_envelope_growth_rate_recovers_exponential():
    env = [1e-4 * math.exp(0.3 * k) for k in range(10)]
    g = p2.growth_rate(env)
    assert g["rate_per_block"] == pytest.approx(0.3, rel=1e-9)
    assert g["r2"] == pytest.approx(1.0, abs=1e-9)


def test_growth_rate_handles_zeros_and_short_input():
    assert p2.growth_rate([0.0, 0.0])["rate_per_block"] is None
    assert p2.growth_rate([1.0, 2.0])["rate_per_block"] is None


def test_non_finite_and_empty_rejected():
    with pytest.raises(ValueError):
        p2.odd_even_stats([])
    with pytest.raises(ValueError):
        p2.odd_even_stats([1.0, float("nan")])


# --------------------------------------------------------------------------
# field-level diagnostics
# --------------------------------------------------------------------------
def _checkerboard_fields(nz=6, ny=6, nx=8, steps=40, amp=1e-3):
    ii, jj, kk = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    par = np.where(((ii + jj + kk) % 2) == 0, 1.0, -1.0)
    t = np.arange(steps)
    return amp * par[None, ...] * ((-1.0) ** t)[:, None, None, None]


def test_checkerboard_field_diagnostics():
    f = _checkerboard_fields()
    fr = p2.sign_flip_rate(f)
    assert fr["plain_flip_rate"] == pytest.approx(1.0)
    assert fr["amplitude_weighted_flip_rate"] == pytest.approx(1.0)
    assert fr["active_cell_fraction"] == pytest.approx(1.0)
    assert fr["active_flip_rate"] == pytest.approx(1.0)
    coh = p2.nyquist_map_coherence(f)
    assert coh["coherence"] == pytest.approx(1.0, abs=1e-9)
    assert coh["max_amplitude"] == pytest.approx(1e-3, rel=1e-9)
    par = p2.parity_fraction(p2.nyquist_map(f))
    assert par["parity_fraction"] == pytest.approx(1.0, abs=1e-9)


def test_smooth_travelling_wave_not_flagged():
    nz, ny, nx, steps = 6, 6, 16, 60
    t = np.arange(steps)[:, None, None, None]
    x = np.arange(nx)[None, None, None, :]
    f = 0.05 * np.sin(2.0 * math.pi * (x - 0.1 * t) / 16.0) + 0 * t
    f = np.broadcast_to(f, (steps, nz, ny, nx)).copy()
    fr = p2.sign_flip_rate(f)
    assert fr["active_flip_rate"] is None
    assert fr["active_cell_fraction"] == 0.0
    coh = p2.nyquist_map_coherence(f)
    assert abs(coh["coherence"]) < 0.6
    par = p2.parity_fraction(p2.nyquist_map(f))
    assert par["parity_fraction"] < 0.2


def test_noise_field_flip_rate_saturates_but_weighted_rate_is_low():
    rng = np.random.default_rng(7)
    nz, ny, nx, steps = 5, 5, 6, 50
    base = 0.02 * rng.normal(size=(nz, ny, nx))
    f = base[None, ...] + 1e-6 * rng.normal(size=(steps, nz, ny, nx))
    fr = p2.sign_flip_rate(f)
    # quiet cells: plain rate is noise dominated (about half the steps flip)
    assert fr["plain_flip_rate"] > 0.3
    # but no cell has a Nyquist amplitude above its own fluctuation level
    assert fr["active_cell_fraction"] < 0.05
    assert p2.nyquist_map_coherence(f)["coherence"] < 0.6


def test_nyquist_map_recovers_amplitude():
    f = _checkerboard_fields(amp=2.5e-4, steps=30)
    a = p2.nyquist_map(f)
    assert np.allclose(np.abs(a), 2.5e-4)
    assert a.shape == (6, 6, 8)


def test_nyquist_map_rejects_short_input():
    with pytest.raises(ValueError):
        p2.nyquist_map(np.zeros((1, 4)))
