"""Regression test for the LBM-MCMP-POISEUILLE-F05 tau_upper mapping bug.

The F05 benchmark (symmetric M=1 stratified Poiseuille, ``benchmarks/
LBM-MCMP-POISEUILLE-F05``) historically computed the upper-layer relaxation
time as

    tau_upper = 1/2 + M * (1/3) * (tau_lower - 1/2)          # BUGGY

i.e. with an extra factor of ``cs^2 = 1/3``.  Since ``nu = cs^2 (tau - 1/2)``
the ``cs^2`` factor cancels in the viscosity-ratio mapping and the correct
form is

    tau_upper = 1/2 + M * (tau_lower - 1/2)                  # CORRECT

With the buggy form the M=1 symmetric case (tau_lower=1) ran the upper layer
at ``nu = 1/18`` instead of ``nu = 1/6`` -- i.e. it silently simulated the
M=1/3 viscosity-ratio case, producing a ~50% flow-rate / peak-velocity
overestimate (u_max err 53%, Q_total err 51% in the round-2 verdict).

This test pins the corrected mapping and re-runs a short F05 cell to confirm
the peak velocity now sits on the M=1 closed-form reference (it fails on the
buggy formula, which puts u_max ~40% above the reference).

Reference: Huang, Krafcyk & Luo (2011) J. Comput. Phys. 230:2429-2444,
Eq. 15-18 (two-layer Poiseuille); ``benchmarks/LBM-MCMP-POISEUILLE-F05/
ref_computation.py::case1_mcmp`` (H = ny-2 = 31, verified wall convention).
"""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    compute_tau_upper,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


# --- F05 case parameters (from benchmarks/LBM-MCMP-POISEUILLE-F05/case.json) ---
NY = 33
NX = 4
HALF = 16.0
TAU_LOWER = 1.0
G_X = 5e-5
G_12 = -2.5
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
INTERFACE_WIDTH = 3.0
STEPS = 3000  # short cell: fast, still transient, but u_max already discriminates


def _m1_reference_u_max() -> float:
    """Closed-form M=1 peak velocity, H = ny-2 = 31 (verified wall convention)."""
    H = float(NY - 2)
    nu = CS2 * (TAU_LOWER - 0.5)  # = 1/6
    return G_X * H * H / (8.0 * nu)


@pytest.mark.unit
def test_compute_tau_upper_mapping_is_viscosity_ratio_consistent():
    """tau_upper must satisfy nu_upper = M * nu_lower (the cs^2 cancels)."""
    # M=1, tau_lower=1: both layers at nu=1/6 -> tau_upper = 1.0 (NOT 2/3).
    assert math.isclose(compute_tau_upper(1.0, 1.0), 1.0, rel_tol=1e-12)
    # General M: nu_upper = M * nu_lower exactly.
    for M in (0.5, 1.0, 2.0, 3.0):
        tau_up = compute_tau_upper(TAU_LOWER, M)
        nu_lo = CS2 * (TAU_LOWER - 0.5)
        nu_up = CS2 * (tau_up - 0.5)
        assert math.isclose(nu_up, M * nu_lo, rel_tol=1e-12), (M, nu_up, M * nu_lo)


@pytest.mark.unit
def test_f05_mcmp_u_max_sits_on_m1_reference():
    """A short F05 cell with the corrected tau_upper must peak at the M=1
    closed-form parabola (the buggy formula puts it ~40% above)."""
    ref_u_max = _m1_reference_u_max()
    rec = run_case(
        ny=NY,
        nx=NX,
        half=HALF,
        tau_lower=TAU_LOWER,
        tau_upper=compute_tau_upper(TAU_LOWER, 1.0),
        G_x=G_X,
        steps=STEPS,
        G_12=G_12,
        u_eq="viscous",
        force_scheme="guo",
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode="mirror",
        sc_form="standard",
    )
    assert rec["finite"], "run must stay finite"
    u_max = rec["u_max_mix"]
    err = abs(u_max - ref_u_max) / ref_u_max
    # 10% tolerance: the cell is short (3000 steps, still transient); the
    # buggy formula gives ~40% error here, so 10% cleanly discriminates.
    assert err < 0.10, (
        f"u_max={u_max:.6f} vs M=1 ref {ref_u_max:.6f} (err {err * 100:.1f}%); "
        f"tau_upper={compute_tau_upper(TAU_LOWER, 1.0)} -- is the cs^2 factor "
        f"leaking into the viscosity-ratio mapping?"
    )
