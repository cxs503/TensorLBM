"""Characterization test for the LBM-MCMP-POISEUILLE-M5 'viscous'-coupling bias.

Mission m33053 (R2): the M=5 two-layer stratified Poiseuille case FAILs the
5% Q_total gate (Q_mix=0.270327 vs the verified single-fluid reference
Q=0.253010, +6.84%).  This test pins the *root cause* so a future solver
fix can be measured against it:

1. The verified reference is the correct stress-continuous single-fluid
   mixture-momentum solution ``(nu_mix u')' = -G`` -- it is reproduced to
   <1% by a direct numerical integration for any interface width, i.e. the
   reference is NOT a diffuse-interface artefact and must not be "corrected".

2. The ``u_eq="viscous"`` coupling
   ``u_visc = (rho1/tau1 u1 + rho2/tau2 u2)/(rho1/tau1 + rho2/tau2)``
   does NOT enforce co-motion: the two component momentum equations
   ``nu_sigma u_sigma'' + G + (u_visc - u_sigma)/tau_sigma = 0`` have no
   co-moving solution when ``nu_1 != nu_2``.  The coupled-system Q_mix is
   therefore >5% above the single-fluid reference at M=5 -- the bias is
   intrinsic to the coupling, not a wall/viscosity-convention shift.

3. The LBM model's measured Q_mix (runs/mcmp_poiseuille_m5_r2.json) sits
   between the coupled 'viscous' system and the sharp-step ``u''=-G/nu_mix``
   limit, i.e. it is consistent with the coupling bias.

Reference: benchmarks/verified/mcmp_stratified_poiseuille/analytic.py
(closed-form two-layer solution, H=ny-2=31, h=15.5, mixture viscosities
nu_lower=0.36667, nu_upper=0.63333); REPORT.md section 2 (wall calibration).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_reference,
)

# --- M=5 case parameters (from benchmarks/LBM-MCMP-POISEUILLE-M5/case.json) ---
NY = 33
TAU_LOWER = 1.0
TAU_UPPER = 3.0
G_X = 5e-5
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
H = 31.0  # verified half-way wall convention (H = ny - 2)
HALF = 15.5  # volume-conserving interface (h = half - 0.5)


def _mixture_viscosities() -> tuple[float, float]:
    """Density-weighted mixture viscosities of the two layers (primary rule)."""
    return layer_viscosities(TAU_LOWER, TAU_UPPER, RHO_HEAVY, RHO_LIGHT, "mixture")


def _single_fluid_reference() -> dict:
    """The verified closed-form two-layer reference (half-way + mixture)."""
    nu_l, nu_u = _mixture_viscosities()
    return layered_reference(NY, dict(H=H, h=HALF), G_X, nu_l, nu_u)


def _solve_mixture_momentum(nu_profile: np.ndarray, y: np.ndarray) -> float:
    """Solve the stress-continuous single-fluid equation (nu u')' = -G.

    u' = (-G y + C1)/nu,  u(0)=0, u(H)=0  ->  C1 = G*int(y/nu)/int(1/nu).
    """
    dy = y[1] - y[0]
    inv = 1.0 / nu_profile
    C1 = G_X * np.sum(y * inv) * dy / (np.sum(inv) * dy)
    u = np.cumsum((-G_X * y + C1) / nu_profile) * dy
    u = u - u[0]
    return float(np.sum(np.abs(u)) * dy) if False else float(np.sum(np.abs(u)) * dy)


def _solve_mixture_momentum_q(nu_profile: np.ndarray, y: np.ndarray) -> float:
    """Q = int_0^H u(y) dy for the stress-continuous single-fluid solution."""
    dy = y[1] - y[0]
    inv = 1.0 / nu_profile
    C1 = G_X * np.sum(y * inv) * dy / (np.sum(inv) * dy)
    u = np.cumsum((-G_X * y + C1) / nu_profile) * dy
    u = u - u[0]
    return float(np.sum(u) * dy)


def _solve_viscous_coupled(
    nu1: float,
    nu2: float,
    tau1: float,
    tau2: float,
    rho1: np.ndarray,
    rho2: np.ndarray,
    y: np.ndarray,
) -> float:
    """Q_mix of the coupled 'viscous' two-component system.

    nu_sigma u_sigma'' + G + (u_visc - u_sigma)/tau_sigma = 0,
    u_visc = (rho1/tau1 u1 + rho2/tau2 u2)/(rho1/tau1 + rho2/tau2),
    u_sigma(0)=u_sigma(H)=0.  Returns Q_mix = int (rho1 u1 + rho2 u2)/(rho1+rho2).
    """
    dy = y[1] - y[0]
    N = len(y)
    A = np.zeros((2 * N, 2 * N))
    b = np.zeros(2 * N)
    for i in range(N):
        w1 = rho1[i] / tau1
        w2 = rho2[i] / tau2
        wt = w1 + w2
        # u1 equation
        r = 2 * i
        A[r, r] = -2 * nu1 / dy**2 + w1 / (wt * tau1) - 1 / tau1
        if i > 0:
            A[r, r - 2] = nu1 / dy**2
        if i < N - 1:
            A[r, r + 2] = nu1 / dy**2
        A[r, r + 1] = w2 / (wt * tau1)
        b[r] = -G_X
        # u2 equation
        r = 2 * i + 1
        A[r, r] = -2 * nu2 / dy**2 + w2 / (wt * tau2) - 1 / tau2
        if i > 0:
            A[r, r - 2] = nu2 / dy**2
        if i < N - 1:
            A[r, r + 2] = nu2 / dy**2
        A[r, r - 1] = w1 / (wt * tau2)
        b[r] = -G_X
    # Dirichlet u1(0)=u1(H)=u2(0)=u2(H)=0
    A[0, :] = 0
    A[0, 0] = 1
    b[0] = 0
    A[1, :] = 0
    A[1, 1] = 1
    b[1] = 0
    A[2 * N - 2, :] = 0
    A[2 * N - 2, 2 * N - 2] = 1
    b[2 * N - 2] = 0
    A[2 * N - 1, :] = 0
    A[2 * N - 1, 2 * N - 1] = 1
    b[2 * N - 1] = 0
    sol = np.linalg.solve(A, b)
    u1 = sol[0::2]
    u2 = sol[1::2]
    umix = (rho1 * u1 + rho2 * u2) / (rho1 + rho2)
    return float(np.sum(umix) * dy)


@pytest.mark.unit
def test_single_fluid_reference_is_stress_continuous_solution():
    """The verified reference is reproduced by (nu_mix u')' = -G to <1%.

    This proves the reference is the correct stress-continuous single-fluid
    solution and is NOT a diffuse-interface artefact -- it must not be
    'corrected' to make the M=5 case pass.
    """
    ref = _single_fluid_reference()
    nu_l, nu_u = _mixture_viscosities()
    y = np.linspace(0, H, 2000)
    # sharp step (the closed-form limit)
    nu_step = np.where(y <= HALF, nu_l, nu_u)
    Q_step = _solve_mixture_momentum_q(nu_step, y)
    # diffuse tanh (width=3, the model's initial interface)
    alpha = 0.5 * (1 - np.tanh((y - 16.0) / 3.0))
    rho1 = RHO_HEAVY * alpha + RHO_LIGHT * (1 - alpha)
    rho2 = RHO_LIGHT * alpha + RHO_HEAVY * (1 - alpha)
    nu_tanh = (rho1 * (1 / 6) + rho2 * (5 / 6)) / (rho1 + rho2)
    Q_tanh = _solve_mixture_momentum_q(nu_tanh, y)
    for Q in (Q_step, Q_tanh):
        err = abs(Q - ref["Q_total"]) / ref["Q_total"]
        assert err < 0.01, (
            f"single-fluid (nu u')'=-G gives Q={Q:.6f} vs verified ref "
            f"{ref['Q_total']:.6f} (err {err * 100:.2f}%) -- the reference "
            f"is NOT reproduced by the stress-continuous equation"
        )


@pytest.mark.unit
def test_viscous_coupling_bias_exceeds_5pct_at_m5():
    """The 'viscous' coupled two-component system is >5% above the single-fluid
    reference at M=5 -- the bias is intrinsic to the coupling (no co-motion)."""
    ref = _single_fluid_reference()
    nu_l, nu_u = _mixture_viscosities()
    nu1 = 1 / 6  # component 1 (heavy, tau_lower)
    nu2 = 5 / 6  # component 2 (light, tau_upper)
    y = np.linspace(0, H, 400)
    # use the model's steady-state alpha profile (sharp interface, rows 15-16)
    alpha = np.zeros_like(y)
    alpha[y < 15.0] = 1.0
    alpha[(y >= 15.0) & (y < 16.0)] = 0.5 * (
        1 - np.tanh((y[(y >= 15.0) & (y < 16.0)] - 15.5) / 0.5)
    )
    alpha[y >= 16.0] = 0.0
    rho1 = RHO_HEAVY * alpha + RHO_LIGHT * (1 - alpha)
    rho2 = RHO_LIGHT * alpha + RHO_HEAVY * (1 - alpha)
    Q_coupled = _solve_viscous_coupled(nu1, nu2, TAU_LOWER, TAU_UPPER, rho1, rho2, y)
    err = (Q_coupled - ref["Q_total"]) / ref["Q_total"]
    assert err > 0.05, (
        f"coupled 'viscous' system Q={Q_coupled:.6f} vs single-fluid ref "
        f"{ref['Q_total']:.6f} (err {err * 100:.2f}%) -- expected >5% bias "
        f"from the non-co-moving 'viscous' coupling at M=5"
    )


@pytest.mark.unit
def test_model_q_mix_is_above_single_fluid_reference():
    """The recorded M=5 model Q_mix is >5% above the single-fluid reference
    (the R1/R2 FAIL), pinning the current solver state for future fixes."""
    ref = _single_fluid_reference()
    run_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs",
        "mcmp_poiseuille_m5_r2.json",
    )
    if not os.path.exists(run_path):
        pytest.skip("run record runs/mcmp_poiseuille_m5_r2.json not present")
    with open(run_path) as f:
        rec = json.load(f)
    Q_model = rec["got"]["Q_total"]
    err = (Q_model - ref["Q_total"]) / ref["Q_total"]
    assert err > 0.05, (
        f"model Q_mix={Q_model:.6f} vs single-fluid ref {ref['Q_total']:.6f} "
        f"(err {err * 100:.2f}%) -- expected >5% (the R1/R2 FAIL)"
    )
