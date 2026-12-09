"""Regression test for benchmark LBM-PORTER-B2-LAYERED-STOKES (R2 fix, m30899).

R1 (m30829) FAILED: the bare Porter 2012 4th-order explicit forcing
(``tensorlbm.porter_forcing``, no phase-separation force) loses the two-layer
viscosity structure for M >= 5 — the two components diffuse to ~0.5/0.5 and
the velocity profile collapses to a single-phase parabola (|err Q| = 27 % /
37 % for M = 5 / 10 vs the half-way analytic reference).

R2 fix: the two-component layered Stokes channel is driven through the
*solver-side* two-layer Poiseuille API
(``tensorlbm.cases.two_layer_poiseuille.run_two_layer_poiseuille``), which
combines the Shan–Chen two-component phase-separation force (``G_12 < 0``,
``sc_form="edm"``, ``wall_mode="mirror"``) with the Guo (2002) second-order
body-force term and the viscosity-weighted (``u_eq="viscous"``) equilibrium
velocity.  This keeps the two components separated (``phi_contrast = 1``) and
reproduces the analytic two-layer Stokes profile (interface velocity /
shear-stress continuity) for M in {1,5,10} within the 10 % Q_total tolerance.

This test pins the acceptance path: for each M in {1,5,10} the simulated
``Q_mix`` must be within 10 % of the analytic two-layer solution under the
*measured* half-way wall convention (``H = ny-2 = 31``, ``h = 15.5``).

Reference values (half-way, continuous Q_total, from
``benchmarks/verified/mcmp_stratified_poiseuille/analytic.py``):
    M=1: Q = 0.744775 ; M=5: Q = 0.297910 ; M=10: Q = 0.203967
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (
    CS2,
    layered_poiseuille,
)
from tensorlbm.cases.two_layer_poiseuille import run_two_layer_poiseuille

# ---------------------------------------------------------------------------
# Constants (benchmark case, R2 acceptance path)
# ---------------------------------------------------------------------------

NY = 33
NX = 4
G_X = 5e-5
TAU_LOWER = 1.0
G12 = -2.7
RHO_HEAVY = 0.85
RHO_LIGHT = 0.15
STEPS = 5000
TOL = 0.10  # 10 % on Q_total


def _halfway_reference(M: float) -> float:
    """Analytic two-layer Q_total under the half-way wall convention (H=ny-2)."""
    nu_lower = CS2 * (TAU_LOWER - 0.5)
    nu_upper = M * nu_lower
    ref = layered_poiseuille(NY, (NY - 2) / 2.0, G_X, nu_lower, nu_upper, H=float(NY - 2))
    return float(ref["Q_total"])


@pytest.mark.parametrize("M", [1.0, 5.0, 10.0])
def test_two_layer_stokes_q_within_tolerance(M: float):
    """Q_mix of the SC-separated two-layer channel is within 10 % of the
    analytic two-layer Stokes solution (half-way convention) for M in {1,5,10}.

    This is the R2 acceptance path: it FAILS for the R1 bare-Porter scheme
    (no phase separation, |err Q| = 27 % / 37 % for M = 5 / 10) and PASSES for
    the R2 ``run_two_layer_poiseuille`` configuration.
    """
    tau_upper = 0.5 + M * (TAU_LOWER - 0.5)
    rec = run_two_layer_poiseuille(
        ny=NY,
        nx=NX,
        steps=STEPS,
        G_x=G_X,
        G_12=G12,
        tau_lower=TAU_LOWER,
        tau_upper=tau_upper,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=3.0,
        wall_mode="mirror",
        sc_form="edm",
        u_eq="viscous",
        force_scheme="guo",
    )
    assert rec["finite"], f"M={M}: non-finite state"
    assert rec["phi_contrast"] > 0.5, (
        f"M={M}: components not separated (phi={rec['phi_contrast']:.3f})"
    )

    Q_sim = float(rec["Q_mix"])
    Q_ref = _halfway_reference(M)
    rel_err = (Q_sim - Q_ref) / Q_ref
    assert abs(rel_err) <= TOL, (
        f"M={M}: |err Q| = {abs(rel_err) * 100:.2f}% > {TOL * 100:.0f}% "
        f"(Q_sim={Q_sim:.6f}, Q_ref={Q_ref:.6f})"
    )


def test_two_layer_stokes_interface_velocity_continuity():
    """The mixture velocity profile is continuous at the interface (no jump)."""
    M = 10.0
    tau_upper = 0.5 + M * (TAU_LOWER - 0.5)
    rec = run_two_layer_poiseuille(
        ny=NY,
        nx=NX,
        steps=STEPS,
        G_x=G_X,
        G_12=G12,
        tau_lower=TAU_LOWER,
        tau_upper=tau_upper,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=3.0,
        wall_mode="mirror",
        sc_form="edm",
        u_eq="viscous",
        force_scheme="guo",
    )
    u = np.asarray(rec["u_profile_mix"], float)
    # interface at row ny//2 = 16 (y = 15.5); check the profile is smooth there
    # (the analytic two-layer solution has continuous velocity and shear stress)
    jump = abs(float(u[16]) - float(u[15]))
    assert jump < 1e-3, f"interface velocity jump = {jump:.5f} (should be ~0)"
