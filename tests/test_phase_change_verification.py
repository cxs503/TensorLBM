"""Phase-change verification tests for LBM multiphase flows.

Covers A1-A8 from mission m34620.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.phase_change_verification import (
    run_clausius_clapeyron,
    run_droplet_oscillation,
    run_latent_heat_conservation,
    run_laplace_verification,
    run_mass_conservation,
    run_rayleigh_plesset_collapse,
    run_rt_instability,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# A1. Laplace pressure
# ---------------------------------------------------------------------------


@pytest.mark.physics
def test_laplace_pressure_5_radii_error_lt_2pct() -> None:
    """A1: ΔP = 2σ/R for R ∈ [5, 20], error < 2%."""
    res = run_laplace_verification(
        radii=[5.0, 8.0, 10.0, 15.0, 20.0],
        sigma=0.05,
        nu=0.05,
        width=4.0,
        n_steps=500,
        ny=32,
        nx=32,
    )
    assert res["pass"], f"Laplace pressure error: {res['sigma_ratio_max_err']:.3%}"
    assert res["sigma_ratio_max_err"] < 0.02


# ---------------------------------------------------------------------------
# A2. Droplet oscillation
# ---------------------------------------------------------------------------


@pytest.mark.physics
def test_droplet_oscillation_3_modes_error_lt_5pct() -> None:
    """A2: Droplet oscillation period vs Rayleigh frequency, error < 5% (3 modes)."""
    for mode in [2, 3, 4]:
        res = run_droplet_oscillation(
            mode=mode,
            amplitude=0.1,
            sigma=0.05,
            nu=0.05,
            width=4.0,
            n_steps=500,
            ny=32,
            nx=32,
        )
        assert res.get("pass", False), f"Mode {mode}: rel_err={res.get('rel_err', float('nan')):.3%}"


# ---------------------------------------------------------------------------
# A3. Clausius-Clapeyron slope
# ---------------------------------------------------------------------------


@pytest.mark.physics
def test_clausius_clapeyron_slope_error_lt_10pct() -> None:
    """A3: Clausius-Clapeyron slope dP_sat/dT vs ideal-gas approx, error < 10%."""
    res = run_clausius_clapeyron(
        T_ref=300.0,
        P_ref=101325.0,
        L_v=2.26e6,
        R_gas=461.5,
        T_range=[290.0, 295.0, 300.0, 305.0, 310.0],
    )
    assert res["pass"], f"Clausius-Clapeyron slope error: {res['max_rel_err']:.3%}"
    assert res["max_rel_err"] < 0.10


# ---------------------------------------------------------------------------
# A4. Latent heat conservation
# ---------------------------------------------------------------------------


@pytest.mark.physics
def test_latent_heat_conservation_error_lt_1pct() -> None:
    """A4: Evaporation/condensation latent heat conservation, error < 1%."""
    res = run_latent_heat_conservation(
        n_steps=10,
        dt=1.0,
        L_v=1.0,
    )
    assert res["pass"], f"Latent heat conservation error: {res['rel_err']:.3%}"
    assert res["rel_err"] < 0.01


# ---------------------------------------------------------------------------
# A5. Rayleigh-Plesset collapse
# ---------------------------------------------------------------------------


@pytest.mark.physics
def test_rayleigh_plesset_collapse_trajectory_error_lt_15pct() -> None:
    """A5: Rayleigh-Plesset R(t) trajectory vs ODE, error < 15%."""
    res = run_rayleigh_plesset_collapse(
        r0=10.0,
        dp=1.0,
        rho_l=2.65,
        n_steps=40_000,
    )
    assert res["pass"], f"Rayleigh-Plesset collapse error: {res['rel_err']:.3%}"
    assert res["rel_err"] < 0.15


# ---------------------------------------------------------------------------
# A6. Rayleigh-Taylor instability
# ---------------------------------------------------------------------------


@pytest.mark.physics
def test_rt_instability_growth_rate_error_lt_30pct() -> None:
    """A6: Rayleigh-Taylor instability growth rate vs linear theory, error < 30%."""
    res = run_rt_instability(
        At=0.2,
        k=0.1,
        g=0.01,
        n_steps=1000,
    )
    assert res["pass"], f"RT instability growth rate error: {res['rel_err']:.3%}"
    assert res["rel_err"] < 0.30


# ---------------------------------------------------------------------------
# A7. Negative control: mass conservation
# ---------------------------------------------------------------------------


@pytest.mark.physics
def test_mass_conservation_drift_lt_0_1pct() -> None:
    """A7: Bubble mass conservation without phase change, drift < 0.1%."""
    res = run_mass_conservation(
        n_steps=100,
        rho_init=1.5,
    )
    assert res["pass"], f"Mass conservation drift: {res['drift']:.3%}"
    assert res["drift"] < 0.001


# ---------------------------------------------------------------------------
# A8. Plot generation
# ---------------------------------------------------------------------------


@pytest.mark.physics
def test_plot_generation() -> None:
    """A8: Generate 3 plots: Laplace curve, collapse trajectory, jet velocity field."""
    from tensorlbm.phase_change_verification import generate_plots
    import tempfile

    results = {
        "laplace": run_laplace_verification(
            radii=[5.0, 8.0, 10.0, 15.0, 20.0],
            sigma=0.05,
            nu=0.05,
            width=4.0,
            n_steps=500,
            ny=32,
            nx=32,
        ),
        "rayleigh_plesset": run_rayleigh_plesset_collapse(),
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        paths = generate_plots(results, output_dir)
        assert len(paths) == 3
        for p in paths:
            assert p.exists()
            assert p.suffix == ".png"
