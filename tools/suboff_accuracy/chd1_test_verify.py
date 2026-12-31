"""CH-D1: tests of the independent verification estimators and detectors.

The tests exercise the synthetic ground truth behind the three independent
tools used in the challenge: the odd/even + Nyquist estimators, the
block-boundary restart-artifact detector, and the growth-rate sign-stability
permutation test (plus the stitching / contiguity rule).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chd1_verify as V  # noqa: E402


def _period2_series(n: int, amp: float, rate: float = 0.0, base: float = 20.0) -> list[float]:
    return [base + amp * math.exp(rate * t) * (-1.0) ** t for t in range(n)]


def test_estimator_recovers_synthetic_odd_even_and_nyquist_bins() -> None:
    n = 2000
    base = 10.0
    amp = 5.0e-3
    # pure period-2 component: odd/even relative value is 2*amp/base exactly
    x = np.array(_period2_series(n, amp, 0.0, base), dtype=np.float64)
    oe = V.odd_even_stats(x)
    assert oe["odd_even_rel"] == pytest.approx(2.0 * amp / base, rel=1e-6)
    assert oe["alternation_index"] == pytest.approx(2.0 * amp / base, rel=1e-6)
    assert oe["coherence"] == pytest.approx(1.0, abs=1e-9)

    t = np.arange(n, dtype=np.float64)
    # pure Nyquist bin + a slower cosine: bin ratio and amplitude are analytic
    slow_amp = 1.0e-3
    y = base + amp * (-1.0) ** t + slow_amp * np.cos(2.0 * math.pi * t / 50.0)
    ny = V.nyquist_stats(y)
    # RMS amplitude of the (-1)^t component relative to mean |y| is amp/base
    assert ny["nyquist_amp_rel"] == pytest.approx(amp / base, rel=2e-3)
    # Nyquist power / strongest other bin power: (amp*n)^2 / (2*(slow_amp*n/2)^2)
    expected_ratio = (amp**2) / (0.5 * slow_amp**2)
    assert ny["nyquist_to_next"] == pytest.approx(expected_ratio, rel=0.05)
    assert ny["dominant_is_nyquist"] is True
    assert ny["dominant_period_steps"] == pytest.approx(2.0)

    # a linear drift must not show up as a Nyquist component
    drift = base + 1.0e-2 * t
    nyd = V.nyquist_stats(drift)
    assert nyd["nyquist_amp_rel"] < 1.0e-12

    # classify: a coherent period-2 mode of 1e-3 relative trips the gate
    big = V.classify(_period2_series(n, 5.0e-3, 0.0, base))
    assert big["odd_even"]["odd_even_rel"] == pytest.approx(1.0e-3, rel=1e-6)
    assert "odd_even_rel" in big["gate_trips"]
    assert big["label"] == "period2" and not big["prereg_gate_pass"]
    quiet = V.classify(np.full(n, base) + 1.0e-6 * np.cos(2 * math.pi * t / 50.0))
    assert quiet["label"] in ("stationary", "transient", "nonstationary")
    assert quiet["prereg_gate_pass"] is True


def test_boundary_detector_catches_injected_restart_artifact() -> None:
    n = 4000
    base = 20.0
    rate = 3.0e-3
    clean = np.array(_period2_series(n, 1.0e-8, rate, base), dtype=np.float64)
    clean_rep = V.boundary_report(clean, [1200, 1870, 3000])
    assert clean_rep["clean"] is True
    assert clean_rep["flagged_material"] == []

    # inject a restart artefact at step 1870: the alternating component is
    # re-seeded (plus a delayed two-step burst like the observed series)
    injected = clean.copy()
    tt = np.arange(n, dtype=np.float64)
    seed = 1.0e-3 * np.exp(rate * (tt - 1870.0)) * (-1.0) ** tt
    mask = tt >= 1872
    injected[mask] += seed[mask]
    rep = V.boundary_report(injected, [1200, 1870, 3000])
    flagged = {r["boundary_step"]: r for r in rep["flagged_material"]}
    assert 1870 in flagged
    assert 1200 not in flagged and 3000 not in flagged
    assert flagged[1870]["amp_post_over_pre"] > 10.0
    assert rep["clean"] is False
    # the plain adjacent-step jump of the injection is not unusually large
    # (the mode has to turn on over one period), so the amplitude detector,
    # not the raw step difference, is what catches it
    assert flagged[1870]["jump_ratio"] < 5.0


def test_noise_growth_rate_fit_sign_is_unstable() -> None:
    rng = np.random.default_rng(7)
    n = 4000
    noise = np.array([20.0 + 1.0e-3 * float(rng.standard_normal()) for _ in range(n)])
    g = V.growth_block(noise, 2000)
    fit = g["primary_detrended_fit"]
    assert fit["r2"] is not None and fit["r2"] < 0.05
    perm = g["permutation"]
    assert perm is not None
    assert 0.3 < perm["fraction_positive_slope"] < 0.7
    assert perm["p_two_sided_abs_slope"] > 0.05

    # a real exponential growth is recovered and its sign is stable
    grown = np.array(_period2_series(n, 1.0e-6, 5.0e-4, 20.0), dtype=np.float64)
    gg = V.growth_block(grown, 2000)
    gf = gg["primary_detrended_fit"]
    assert gf["rate_per_step"] == pytest.approx(5.0e-4, rel=0.05)
    assert gf["r2"] > 0.9
    # the shuffled null puts the observed slope far in the tail
    assert gg["permutation"]["p_two_sided_abs_slope"] < 0.01


def test_stitch_contiguity_and_overlap_mixed_realisation() -> None:
    def job(idx: int, start: int, done: int, rc: int, ckpt: int, values: list[float]) -> dict:
        return {
            "name": f"fake_{idx}",
            "run": {"steps_completed": done, "rc": rc},
            "driver": {
                "job_index": idx,
                "start_step": start,
                "checkpoint_step": ckpt,
                "dtype_observed": "torch.float64",
                "inlet_sponge": False,
                "far_field_once": False,
            },
            "series": {"ke_roi": values},
        }

    first = job(1, 0, 12, rc=3, ckpt=10, values=[float(i) for i in range(12)])
    # resumed at 10, re-simulates 10..14; matches the first job for 10, 11
    # and diverges from step 12 on (mixed realisation)
    second_values = [10.0, 99.0, 100.0, 101.0, 102.0]
    second = job(2, 0, 5, rc=4, ckpt=15, values=second_values)
    st = V.stitch_jobs([second, first])
    assert st["steps"] == 15
    assert st["contiguous"] is True and st["no_duplicate_steps"] is True
    assert st["boundaries"] == [10]
    assert st["series"][9] == pytest.approx(9.0)
    assert st["series"][10] == pytest.approx(10.0)
    assert st["series"][11] == pytest.approx(99.0)
    assert len(st["overlaps"]) == 1
    ov = st["overlaps"][0]
    assert ov["n_steps"] == 2
    assert ov["first_step_diff_gt_1e-9"] == 11
    # step 10 matches (10.0), step 11 diverges (11.0 vs 99.0)
    assert ov["max_abs_diff"] == pytest.approx(88.0)

    # a first job whose declared start does not match the empty history is rejected
    with pytest.raises(ValueError):
        V.stitch_jobs([job(1, 5, 5, 0, 10, [0.0] * 5)])


def test_subwindow_scan_finds_first_window_above_gate() -> None:
    n = 4000
    x = np.full(n, 20.0)
    tt = np.arange(n, dtype=np.float64)
    # quiet until step 2200, then a period-2 mode above the gate
    mask = tt >= 2200
    x[mask] += 2.0e-2 * (-1.0) ** tt[mask]
    scan = V.subwindow_scan(x, 1000, 100)
    assert scan["first_above_gate_start_step"] is not None
    assert 2100 <= scan["first_above_gate_start_step"] <= 2300
    assert scan["worst_odd_even_rel"]["value"] >= 1.0e-3
