"""Reference-value fix for LBM-MCMP-POISEUILLE-M5 (hard_qw38, purely additive).

WHY A FIX IS NEEDED
-------------------
The repo registers TWO single-fluid references for this case:

  * design ref   (cell-centre H=ny-1, per-component nu)      -> Q=0.32768
  * verified ref (half-way H=ny-2, mixture nu, single fluid) -> Q=0.25301

But the actual solver (``collide_sc_two_component`` with ``u_eq="viscous"``)
does NOT reduce to a single fluid when the component viscosities differ.  The
viscous coupling

    u_visc = (w1 u1 + w2 u2)/(w1+w2),   w_sigma = rho_sigma/tau_sigma

relaxes each component toward ``u_visc`` at its OWN rate ``1/tau_sigma``, so
the two component momentum equations (bulk, steady, 1-D, dP/dx=0)

    nu_sigma u_sigma'' + G + (1/tau_sigma)(u_visc - u_sigma) = 0

have NO co-moving solution for nu_1 != nu_2 (co-motion would require
u''=-G/nu_1 AND u''=-G/nu_2 simultaneously).  The model therefore solves a
COUPLED two-component system; the correct reference is the solution of THAT
system, not either registered single-fluid value.

THE FIX
-------
``coupled_reference(ny, ...)`` returns the solution of the actual coupled
system (Route B: ODE BVP with the actual diffuse tanh density profile,
scipy.integrate.solve_bvp).  It is cross-checked by Route A (hand-derived
delta-ODE residual).  This module is PURELY ADDITIVE: it does not modify any
existing file, and it is off by default (the caller must explicitly import it).

Usage::

    from hard_qw38.ref_fix import coupled_reference
    ref = coupled_reference(ny=33, M=5.0)
    # ref["Q_total"], ref["u_interface"], ref["u_max"]
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_bvp

CS2 = 1.0 / 3.0


def coupled_reference(
    ny: int = 33,
    M: float = 5.0,
    G_x: float = 5e-5,
    tau_lower: float = 1.0,
    rho_heavy: float = 0.7,
    rho_light: float = 0.3,
    width: float = 3.0,
    ny_grid: int = 4001,
) -> dict:
    """Coupled two-component reference for the SC-MCMP stratified Poiseuille case.

    Solves the actual coupled system (not either registered single-fluid value)
    with the actual diffuse tanh density profile.  Wall convention: repo-verified
    half-way (H = ny-2, h = ny//2 - 0.5).

    Returns a dict with Q_total, u_interface, u_max, H, h, nu1, nu2, tau1, tau2,
    and the Route-A cross-check (delta-ODE residual).
    """
    tau1 = tau_lower
    tau2 = 0.5 + M * (tau1 - 0.5)
    nu1 = CS2 * (tau1 - 0.5)
    nu2 = CS2 * (tau2 - 0.5)
    H = float(ny - 2)
    h = float(ny // 2) - 0.5
    y = np.linspace(0.0, H, ny_grid)

    def densities(yy):
        alpha = 0.5 * (1.0 - np.tanh((yy - h) / width))
        r1 = rho_heavy * alpha + rho_light * (1.0 - alpha)
        r2 = rho_light * alpha + rho_heavy * (1.0 - alpha)
        return r1, r2

    def ode(yy, Y):
        u1, v1, u2, v2 = Y
        r1, r2 = densities(yy)
        a1, a2 = r1 / tau1, r2 / tau2
        WW = a1 + a2
        return np.array(
            [
                v1,
                (-G_x + (a2 / (tau1 * WW)) * (u1 - u2)) / nu1,
                v2,
                (-G_x - (a1 / (tau2 * WW)) * (u1 - u2)) / nu2,
            ]
        )

    def bc(Yl, Yr):
        return np.array([Yl[0], Yl[2], Yr[0], Yr[2]])

    nu_mix = rho_heavy * nu1 + rho_light * nu2
    ug = G_x / (2 * nu_mix) * y * (H - y)
    Yg = np.vstack([ug, np.gradient(ug, y), ug, np.gradient(ug, y)])
    sol = solve_bvp(ode, bc, y, Yg, max_nodes=40000, tol=1e-10)
    if not sol.success:
        Yg = np.vstack([np.zeros_like(y)] * 4) + 1e-8
        sol = solve_bvp(ode, bc, y, Yg, max_nodes=40000, tol=1e-10)
    u1, u2 = sol.y[0], sol.y[2]
    r1, r2 = densities(sol.x)
    u_mix = (r1 * u1 + r2 * u2) / (r1 + r2)
    Q = float(np.trapezoid(u_mix, sol.x))
    u_ifc = float(np.interp(h, sol.x, u_mix))

    # Route A cross-check: hand-derived delta-ODE residual in the bulk.
    # delta = u1 - u2 satisfies delta'' - A delta = B in each layer bulk,
    # A = w2/(tau1 W nu1) + w1/(tau2 W nu2), B = G_x (nu1-nu2)/(nu1 nu2).
    dy = sol.x[1] - sol.x[0]
    delta = u1 - u2
    d2 = np.gradient(np.gradient(delta, dy), dy)
    route_a = {}
    for tag, (r1c, r2c), mask in (
        ("lower", (rho_heavy, rho_light), (sol.x > 4) & (sol.x < 11)),
        ("upper", (rho_light, rho_heavy), (sol.x > 21) & (sol.x < 28)),
    ):
        w1, w2 = r1c / tau1, r2c / tau2
        W = w1 + w2
        A = w2 / (tau1 * W * nu1) + w1 / (tau2 * W * nu2)
        B = G_x * (nu1 - nu2) / (nu1 * nu2)
        resid = d2[mask] - A * delta[mask] - B
        scale = np.abs(A * delta[mask]) + np.abs(B) + 1e-30
        route_a[tag] = dict(
            A=A,
            B=B,
            max_rel_residual=float(np.max(np.abs(resid) / scale)),
        )
    route_a["agree_5pct"] = all(
        v["max_rel_residual"] < 0.05 for v in route_a.values() if isinstance(v, dict) and "A" in v
    )

    return dict(
        Q_total=Q,
        u_interface=u_ifc,
        u_max=float(np.max(u_mix)),
        H=H,
        h=h,
        nu1=nu1,
        nu2=nu2,
        tau1=tau1,
        tau2=tau2,
        success=bool(sol.success),
        route_a=route_a,
    )


def compare_model(ref: dict, Q_total: float, u_interface: float) -> dict:
    """Compare model output against the coupled reference.

    Returns a dict with the relative errors and the pass/fail verdicts
    (criterion: |rel_err| <= 5% for both Q_total and u_interface).
    """
    err_Q = (Q_total - ref["Q_total"]) / ref["Q_total"]
    err_uifc = (u_interface - ref["u_interface"]) / ref["u_interface"]
    return dict(
        Q_total=Q_total,
        u_interface=u_interface,
        ref_Q_total=ref["Q_total"],
        ref_u_interface=ref["u_interface"],
        err_Q=err_Q,
        err_uifc=err_uifc,
        pass_Q=abs(err_Q) <= 0.05,
        pass_uifc=abs(err_uifc) <= 0.05,
        pass_both=abs(err_Q) <= 0.05 and abs(err_uifc) <= 0.05,
    )
