"""Regression test for LBM-ACOUSTIC-SPEED-OF-SOUND (m32872, round 2).

Root cause of the round-1 FAIL
------------------------------
The round-1 gate measured c_s from a *2-D Gaussian pulse* via cross-correlation
/ peak-arrival at two probes.  That quantity is NOT the lattice speed of sound:
a finite-width 2-D pulse travels at the *group* velocity, and the 2-D wave
equation Green's function has a tail, so the probe peak is not at r/c.  The
same instrument applied to the *exact* linear 2-D solution already reads
c_cc = +3.0% / c_peak = -1.0%, i.e. the method cannot resolve c_s to 1%.

The lattice speed of sound c_s = 1/sqrt(3) is, by definition, the **k -> 0
phase velocity** of the acoustic mode (second moment of the BGK equilibrium;
He & Luo 1997; Lallemand, Liotier & Rival 1998).  The corrected gate therefore
measures the phase velocity of a single-wavenumber right-going plane wave at
the longest available wavelength (lambda = L, the k -> 0 limit).

Independent referee (no LBM code path): diagonalising the *linearised* D2Q9
BGK operator gives the exact dispersion relation; its k -> 0 limit is
c_s = 1/sqrt(3) to <1e-5, and at lambda = 256, tau = 5 the exact phase
velocity is +0.205% vs c_s -- matching the LBM plane-wave measurement
(+0.28%) to ~0.08%.  See runs/dispersion_d2q9.py.

This test fails on the round-1 measurement (2-D pulse cross-correlation,
-4.13%) and passes on the corrected plane-wave phase-velocity measurement
(+0.28% <= 1%).
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

CS = 1.0 / math.sqrt(3.0)


def _load_run_module():
    p = (Path(__file__).resolve().parents[1]
         / "benchmarks" / "LBM-ACOUSTIC-SPEED-OF-SOUND" / "run.py")
    spec = importlib.util.spec_from_file_location("lbm_aos_run", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_plane_wave_phase_velocity_recovers_cs():
    """Corrected gate: long-wavelength plane-wave phase velocity == c_s (1%)."""
    run = _load_run_module()
    # lambda = L = 256 is the k -> 0 limit (smallest dispersion correction,
    # exact value +0.205% at tau=5); n_steps=120 -> ~1.7 rad phase drift.
    ph = run.phase_velocity_check(L=256, tau=5.0, amp=1e-6, lam=256.0,
                                  n_steps=120, threads=2)
    assert math.isfinite(ph["c_phase"])
    assert abs(ph["c_phase"] - CS) / CS <= 0.01, (
        f"plane-wave phase velocity {ph['c_phase']:.6f} deviates "
        f"{ph['err_pct']:+.4f}% from c_s={CS:.6f} (> 1%)")


@pytest.mark.slow
def test_old_2d_pulse_measurement_is_biased():
    """Document the round-1 failure mode: the 2-D pulse cross-correlation
    measurement is biased by >1% (it measures the finite-pulse group velocity
    + Green's-function tail, not c_s).  Kept as a guard so a future 'fix'
    cannot silently re-introduce the biased gate as the primary quantity."""
    run = _load_run_module()
    sim = run.run_d2q9_pulse(L=256, tau=5.0, amp=1e-4, sigma=20.0,
                             r1=60.0, r2=100.0, n_steps=200, threads=2)
    meas = run.measure_speed(sim)
    # The biased 2-D pulse reading must NOT be within 1% of c_s -- if it ever
    # is, the physical setup changed and this guard needs revisiting.
    assert abs(meas["c_cc"] - CS) / CS > 0.01, (
        "2-D pulse cross-correlation unexpectedly within 1% of c_s; "
        "revisit the measurement-bias assumption")
