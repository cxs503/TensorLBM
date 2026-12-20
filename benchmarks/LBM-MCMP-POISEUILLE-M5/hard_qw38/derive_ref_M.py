#!/usr/bin/env python3
"""Parameterized reference derivation for LBM-MCMP-POISEUILLE-M5 (any M).

Computes the correct reference (solution of the coupled two-component "viscous"
system with the actual diffuse tanh interface) for a given viscosity ratio M,
and cross-checks it against the hand-derived delta ODE (Route A).  Also verifies
the single-phase limit (M=1) reduces to the single-fluid solution.

Usage:  python3 derive_ref_M.py <M>   (writes ref_M<...>.json + profiles)
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.integrate import solve_bvp

CS2 = 1.0 / 3.0
ny = 33
Gx = 5e-5
tau1 = 1.0
rho_heavy = 0.7
rho_light = 0.3
width = 3.0
H = float(ny - 2)  # 31 (half-way)
h = float(ny // 2) - 0.5  # 15.5


def make(M):
    tau2 = 0.5 + M * (tau1 - 0.5)
    nu1 = CS2 * (tau1 - 0.5)
    nu2 = CS2 * (tau2 - 0.5)
    return tau2, nu1, nu2


def densities(y, h=h, width=width):
    y = np.asarray(y, dtype=float)
    alpha = 0.5 * (1.0 - np.tanh((y - h) / width))
    rho1 = rho_heavy * alpha + rho_light * (1.0 - alpha)
    rho2 = rho_light * alpha + rho_heavy * (1.0 - alpha)
    return rho1, rho2


def layer_AB(rho1, rho2, nu1, nu2, tau2):
    w1, w2 = rho1 / tau1, rho2 / tau2
    W = w1 + w2
    A = w2 / (tau1 * W * nu1) + w1 / (tau2 * W * nu2)
    B = Gx * (nu1 - nu2) / (nu1 * nu2)
    return A, B


def route_b(M):
    tau2, nu1, nu2 = make(M)

    def ode(yy, Y):
        u1, v1, u2, v2 = Y
        r1, r2 = densities(yy)
        a1, a2 = r1 / tau1, r2 / tau2
        WW = a1 + a2
        return np.array(
            [
                v1,
                (-Gx + (a2 / (tau1 * WW)) * (u1 - u2)) / nu1,
                v2,
                (-Gx - (a1 / (tau2 * WW)) * (u1 - u2)) / nu2,
            ]
        )

    def bc(Yl, Yr):
        return np.array([Yl[0], Yl[2], Yr[0], Yr[2]])

    y = np.linspace(0.0, H, 4001)
    nu_mix = rho_heavy * nu1 + rho_light * nu2
    ug = Gx / (2 * nu_mix) * y * (H - y)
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
    # Route A cross-check (delta ODE residual in the bulk)
    dy = sol.x[1] - sol.x[0]
    delta = u1 - u2
    d2 = np.gradient(np.gradient(delta, dy), dy)
    chk = {}
    for tag, (r1c, r2c), mask in (
        ("lower", (rho_heavy, rho_light), (sol.x > 4) & (sol.x < 11)),
        ("upper", (rho_light, rho_heavy), (sol.x > 21) & (sol.x < 28)),
    ):
        A, B = layer_AB(r1c, r2c, nu1, nu2, tau2)
        resid = d2[mask] - A * delta[mask] - B
        scale = np.abs(A * delta[mask]) + np.abs(B) + 1e-30
        chk[tag] = dict(A=A, B=B, max_rel_residual=float(np.max(np.abs(resid) / scale)))
    return dict(
        M=M,
        tau2=tau2,
        nu1=nu1,
        nu2=nu2,
        Q_total=Q,
        u_interface=u_ifc,
        u_max=float(np.max(u_mix)),
        success=bool(sol.success),
        route_A=chk,
        u_mix=u_mix,
        y=sol.x,
        u1=u1,
        u2=u2,
    )


def single_fluid_ref(M):
    """The registered-style single-fluid stress-continuous reference (for comparison)."""
    tau2, nu1, nu2 = make(M)
    # mixture viscosity per layer (density-weighted)
    nu_lo = rho_heavy * nu1 + rho_light * nu2
    nu_up = rho_light * nu1 + rho_heavy * nu2
    # (nu u')' = -G, u(0)=u(H)=0, continuous u and nu u' at h
    a_lo = -Gx / (2 * nu_lo)
    a_up = -Gx / (2 * nu_up)
    k = nu_up / nu_lo
    b_up = (a_up * (h * h - H * H) - a_lo * h * h) / (H - h + k * h)
    b_lo = k * b_up
    c_up = -a_up * H * H - b_up * H
    Q_lo = a_lo * h**3 / 3 + b_lo * h**2 / 2
    Q_up = a_up * (H**3 - h**3) / 3 + b_up * (H * H - h * h) / 2 + c_up * (H - h)
    u_ifc = a_lo * h * h + b_lo * h
    return dict(Q_total=Q_lo + Q_up, u_interface=u_ifc, nu_lo=nu_lo, nu_up=nu_up)


def main():
    M = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    b = route_b(M)
    sf = single_fluid_ref(M)
    out = dict(
        params=dict(
            M=M,
            ny=ny,
            Gx=Gx,
            tau1=tau1,
            tau2=b["tau2"],
            nu1=b["nu1"],
            nu2=b["nu2"],
            H=H,
            h=h,
            width=width,
        ),
        my_ref_coupled=dict(
            Q_total=b["Q_total"],
            u_interface=b["u_interface"],
            u_max=b["u_max"],
            success=b["success"],
        ),
        single_fluid_ref=dict(Q_total=sf["Q_total"], u_interface=sf["u_interface"]),
        route_A_crosscheck=b["route_A"],
    )
    print(json.dumps(out, indent=2))
    tag = f"ref_M{M:g}.json"
    with open(tag, "w") as f:
        json.dump(out, f, indent=2)
    np.savez(f"profiles_M{M:g}.npz", y=b["y"], u_mix=b["u_mix"], u1=b["u1"], u2=b["u2"])


if __name__ == "__main__":
    main()
