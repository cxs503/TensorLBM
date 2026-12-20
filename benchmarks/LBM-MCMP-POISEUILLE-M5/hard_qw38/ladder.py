#!/usr/bin/env python3
"""Resolution ladder for LBM-MCMP-POISEUILLE-M5 (M=5): convergence trend.

For each ny in [33, 49, 65]:
  1. Run the SC two-component solver (identical calls to run_sweep.run_case).
  2. Compute the coupled two-component reference (Route B: ODE BVP with the
     actual diffuse tanh density profile, scipy solve_bvp).
  3. Record Q_total, u_interface, u_max, spurious and their relative errors.

The reference is the solution of the ACTUAL coupled system (not either
registered single-fluid value).  See derive_reference.py for the derivation.

Wall convention: repo-verified half-way (H = ny-2, h = ny//2 - 0.5).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.integrate import solve_bvp

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import (  # noqa: E402
    _init_fields,
    _interface_crossing,
)
from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.d2q9 import macroscopic  # noqa: E402
from tensorlbm.multiphase import collide_sc_two_component  # noqa: E402
from tensorlbm.solver import stream  # noqa: E402

CS2 = 1.0 / 3.0
M = 5.0
Gx = 5e-5
G12 = -2.5
tau1 = 1.0
tau2 = 0.5 + M * (tau1 - 0.5)  # 3.0
rho_heavy, rho_light = 0.7, 0.3
width = 3.0
nu1 = CS2 * (tau1 - 0.5)  # 1/6
nu2 = CS2 * (tau2 - 0.5)  # 5/6


def run_solver(ny: int, steps: int = 30000) -> dict:
    nx, half = 4, ny // 2
    f1, f2, _, _ = _init_fields(ny, nx, half, rho_heavy, rho_light, width, False)
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True
    t0 = time.time()
    for step in range(1, steps + 1):
        f1, f2 = collide_sc_two_component(
            f1,
            f2,
            G_12=G12,
            tau1=tau1,
            tau2=tau2,
            gx=Gx,
            solid_mask=wall,
            u_eq="viscous",
            force_scheme="guo",
            wall_mode="dry",
            sc_form="standard",
        )
        f1, f2 = stream(f1), stream(f2)
        f1, f2 = bounce_back_cells(f1, wall), bounce_back_cells(f2, wall)
    r1, ux1, uy1 = macroscopic(f1)
    r2, ux2, uy2 = macroscopic(f2)
    rho_tot = torch.clamp(r1 + r2, min=1e-12)
    u_mix = (r1 * ux1 + r2 * ux2) / rho_tot
    uy_mix = (r1 * uy1 + r2 * uy2) / rho_tot
    prof = lambda x: x.mean(dim=1)
    u_mix_prof = prof(u_mix)
    uy_mix_prof = prof(uy_mix)
    alpha_prof = prof((r1 - rho_light) / (rho_heavy - rho_light)).clamp(0.0, 1.0)
    y_int = _interface_crossing(alpha_prof)
    j0 = int(math.floor(y_int))
    if 0 <= j0 < ny - 1:
        t = y_int - j0
        u_ifc = (1.0 - t) * u_mix_prof[j0] + t * u_mix_prof[j0 + 1]
    else:
        u_ifc = float("nan")
    return dict(
        Q_total=float(u_mix_prof.sum()),
        u_interface=float(u_ifc),
        u_max_mix=float(u_mix[1:-1].abs().max()),
        spurious_mix=float(uy_mix_prof[1:-1].abs().max()),
        interface_crossing=float(y_int),
        wall_seconds=time.time() - t0,
        u_profile=u_mix_prof.tolist(),
        uy_profile=uy_mix_prof.tolist(),
    )


def route_b_bvp(ny: int) -> dict:
    H = float(ny - 2)
    h = float(ny // 2) - 0.5
    ny_grid = 4001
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
                (-Gx + (a2 / (tau1 * WW)) * (u1 - u2)) / nu1,
                v2,
                (-Gx - (a1 / (tau2 * WW)) * (u1 - u2)) / nu2,
            ]
        )

    def bc(Yl, Yr):
        return np.array([Yl[0], Yl[2], Yr[0], Yr[2]])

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
    return dict(
        Q_total=Q,
        u_interface=u_ifc,
        u_max=float(np.max(u_mix)),
        success=bool(sol.success),
        H=H,
        h=h,
    )


def main():
    out = {
        "M": M,
        "Gx": Gx,
        "tau1": tau1,
        "tau2": tau2,
        "nu1": nu1,
        "nu2": nu2,
        "width": width,
        "runs": [],
    }
    for ny in (33, 49, 65):
        print(f"=== ny={ny} ===", flush=True)
        ref = route_b_bvp(ny)
        print(
            f"  ref: Q={ref['Q_total']:.6f} uifc={ref['u_interface']:.6f} "
            f"umax={ref['u_max']:.6f} success={ref['success']}",
            flush=True,
        )
        sim = run_solver(ny)
        err_Q = (sim["Q_total"] - ref["Q_total"]) / ref["Q_total"]
        err_uifc = (sim["u_interface"] - ref["u_interface"]) / ref["u_interface"]
        spurious_ratio = sim["spurious_mix"] / sim["u_max_mix"]
        rec = dict(
            ny=ny, ref=ref, sim=sim, err_Q=err_Q, err_uifc=err_uifc, spurious_ratio=spurious_ratio
        )
        out["runs"].append(rec)
        print(
            f"  sim: Q={sim['Q_total']:.6f} uifc={sim['u_interface']:.6f} "
            f"umax={sim['u_max_mix']:.6f} spurious={sim['spurious_mix']:.6f} "
            f"({sim['wall_seconds']:.1f}s)",
            flush=True,
        )
        print(
            f"  err: Q={err_Q * 100:+.2f}% uifc={err_uifc * 100:+.2f}% "
            f"spurious/umax={spurious_ratio * 100:.1f}%",
            flush=True,
        )
    with open("ladder.json", "w") as f:
        json.dump(out, f, indent=2)
    print("ladder.json written")


if __name__ == "__main__":
    main()
