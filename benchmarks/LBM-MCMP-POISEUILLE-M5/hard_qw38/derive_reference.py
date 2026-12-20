#!/usr/bin/env python3
"""Independent derivation of the correct reference for LBM-MCMP-POISEUILLE-M5.

Registered references in the repo (both SINGLE-FLUID solutions):
  * design ref   (cell-centre H=ny-1, per-component nu)      -> Q=0.32768
  * verified ref (half-way H=ny-2, mixture nu, single fluid) -> Q=0.25301

But the actual solver (SC two-component BGK, "viscous" u_eq coupling) does NOT
reduce to a single fluid when the component viscosities differ.  The viscous
coupling
    u_visc = (w1 u1 + w2 u2)/(w1+w2),   w_sigma = rho_sigma/tau_sigma
relaxes each component toward u_visc at its OWN rate 1/tau_sigma, so the two
component momentum equations (bulk, steady, 1-D, dP/dx=0)
    nu_sigma u_sigma'' + gx + (1/tau_sigma)(u_visc - u_sigma) = 0
have NO co-moving solution for nu_1 != nu_2 (co-motion would require
u''=-gx/nu_1 AND u''=-gx/nu_2 simultaneously).  The model therefore solves a
COUPLED two-component system; the correct reference is the solution of THAT
system, not either registered single-fluid value.

Two independent routes, cross-checked:
  Route A (hand):  eliminate u_visc to derive, per layer (constant coeffs),
      a single 2nd-order ODE for delta = u1 - u2:
          delta'' - A delta = B,
          A = w2/(tau1 W nu1) + w1/(tau2 W nu2)  (>0),
          B = gx (nu1-nu2)/(nu1 nu2).
      Cross-check: the Route-B numerical delta must satisfy this ODE in the
      layer bulk (residual delta'' - A delta - B ~ 0).
  Route B (numerical ODE BVP): the full coupled system with the ACTUAL
      diffuse (tanh) density profile, scipy.integrate.solve_bvp.  [PRIMARY]

Parameters are the ACTUAL run-script defaults (run.py):
  M=5, ny=33, G_x=5e-5, tau1=1.0, tau2=0.5+M*(tau1-0.5)=3.0,
  rho_heavy=0.7, rho_light=0.3, interface_width=3.0, u_eq="viscous".
Wall convention: repo-verified half-way calibration (H=ny-2=31, h=15.5).
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.integrate import solve_bvp

CS2 = 1.0 / 3.0

# ---- actual run-script parameters -----------------------------------------
M = 5.0
ny = 33
Gx = 5e-5
tau1 = 1.0
tau2 = 0.5 + M * (tau1 - 0.5)  # 3.0
rho_heavy = 0.7
rho_light = 0.3
width = 3.0
H = float(ny - 2)  # 31  (half-way)
h = float(ny // 2) - 0.5  # 15.5
nu1 = CS2 * (tau1 - 0.5)  # 1/6
nu2 = CS2 * (tau2 - 0.5)  # 5/6

# model output (reproduced baseline, runs/mcmp_poiseuille_m5_qw38.json)
MODEL_Q = 0.270327091217041
MODEL_UIFC = 0.012596775057892655


def densities(y):
    y = np.asarray(y, dtype=float)
    alpha = 0.5 * (1.0 - np.tanh((y - h) / width))
    rho1 = rho_heavy * alpha + rho_light * (1.0 - alpha)
    rho2 = rho_light * alpha + rho_heavy * (1.0 - alpha)
    return rho1, rho2


def layer_AB(rho1, rho2):
    w1, w2 = rho1 / tau1, rho2 / tau2
    W = w1 + w2
    A = w2 / (tau1 * W * nu1) + w1 / (tau2 * W * nu2)
    B = Gx * (nu1 - nu2) / (nu1 * nu2)
    return A, B


# ===========================================================================
# Route B: numerical ODE BVP, diffuse (tanh) interface  [PRIMARY reference]
# ===========================================================================
def route_b_bvp(ny_grid=4001):
    y = np.linspace(0.0, H, ny_grid)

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
        u1=u1,
        u2=u2,
        u_mix=u_mix,
        y=sol.x,
        r1=r1,
        r2=r2,
    )


# ===========================================================================
# Route A: hand-derived delta ODE, validated against Route B in the bulk
# ===========================================================================
def route_a_validate(b):
    yb = b["y"]
    dy = yb[1] - yb[0]
    delta = b["u1"] - b["u2"]
    d2 = np.gradient(np.gradient(delta, dy), dy)
    out = {}
    for tag, (r1, r2), mask in (
        ("lower", (rho_heavy, rho_light), (yb > 4) & (yb < 11)),
        ("upper", (rho_light, rho_heavy), (yb > 21) & (yb < 28)),
    ):
        A, B = layer_AB(r1, r2)
        resid = d2[mask] - A * delta[mask] - B
        # normalise by the ODE scale (|A delta| + |B|)
        scale = np.abs(A * delta[mask]) + np.abs(B) + 1e-30
        out[tag] = dict(
            A=A,
            B=B,
            sqrtA=math.sqrt(A),
            max_abs_residual=float(np.max(np.abs(resid))),
            max_rel_residual=float(np.max(np.abs(resid) / scale)),
            delta_mean=float(np.mean(delta[mask])),
        )
    out["agree_5pct"] = all(
        v["max_rel_residual"] < 0.05 for v in out.values() if isinstance(v, dict) and "A" in v
    )
    return out


def main():
    b = route_b_bvp()
    a = route_a_validate(b)
    out = dict(
        params=dict(
            M=M,
            ny=ny,
            Gx=Gx,
            tau1=tau1,
            tau2=tau2,
            nu1=nu1,
            nu2=nu2,
            H=H,
            h=h,
            width=width,
            rho_heavy=rho_heavy,
            rho_light=rho_light,
        ),
        route_A_hand_delta_ODE=a,
        route_B_bvp_diffuse=dict(
            Q_total=b["Q_total"],
            u_interface=b["u_interface"],
            u_max=b["u_max"],
            success=b["success"],
        ),
        registered=dict(
            design_Q=0.32768,
            verified_Q=0.25301,
            design_uifc=0.0128,
            verified_uifc=0.012136363636363633,
        ),
        model=dict(Q_total=MODEL_Q, u_interface=MODEL_UIFC),
    )
    out["model_vs_myref_B"] = dict(
        Q=(MODEL_Q - b["Q_total"]) / b["Q_total"],
        uifc=(MODEL_UIFC - b["u_interface"]) / b["u_interface"],
    )
    out["model_vs_verified"] = dict(
        Q=(MODEL_Q - 0.25301) / 0.25301,
        uifc=(MODEL_UIFC - 0.012136363636363633) / 0.012136363636363633,
    )
    out["model_vs_design"] = dict(
        Q=(MODEL_Q - 0.32768) / 0.32768, uifc=(MODEL_UIFC - 0.0128) / 0.0128
    )
    print(json.dumps(out, indent=2))
    with open("reference_derivation.json", "w") as f:
        json.dump(out, f, indent=2)
    np.savez(
        "profiles.npz", y=b["y"], u_mix=b["u_mix"], u1=b["u1"], u2=b["u2"], r1=b["r1"], r2=b["r2"]
    )


if __name__ == "__main__":
    main()
