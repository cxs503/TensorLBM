#!/usr/bin/env python3
"""Independent verification suite for LBM-COUPETTE-LINEAR (mission 33728, R2).

Beyond the single spec run (``run.py``), this script records the sensitivity
and independent-validation evidence required by the benchmark protocol:

  1. baseline      -- exact spec parameters (nx=32, ny=32, U_lid=0.1, tau=0.8,
                      steps=2000, analytic-ramp IC), as in verdict.json;
  2. IC independence -- start from uniform fluid at rest (init=zero) and measure
                      how many steps are needed to relax to the same steady
                      linear profile (the k=1 vorticity mode decays on
                      H^2/(pi^2*nu) ~ 912 steps at H=30, nu=0.1);
  3. grid convergence -- H=30, 50, 70 (ny=H+2, periodic x):
                      check the profile error decreases with resolution;
  4. precision      -- float32 vs float64 mass drift over 2200 steps
                      (moving-wall injection + BGK is mass conserving in exact
                      arithmetic; float32 rounding leaves a tiny residue);
  5. independent wall-stress estimate from the raw lattice populations:
                      momentum flux across horizontal planes
                      Pi_xy(y) = <sum_q f_q c_qx c_qy>_x must be constant in y
                      (steady, homogeneous Couette) and equal -tau_w; this uses
                      no velocity-profile fit at all and cross-checks
                      tau_w = nu * du/dy.

Run (from repo root, ~4 min, <= 4 threads):
    OMP_NUM_THREADS=4 PYTHONPATH=src python3 benchmarks/LBM-COUPETTE-LINEAR/independent_check.py \
        --out runs/couette_independent.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))
sys.path.insert(0, HERE)

from tensorlbm.d2q9 import OPPOSITE, C, W, equilibrium, macroscopic  # noqa: E402
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

CS2 = 1.0 / 3.0


# ----------------------------------------------------------------------------
# Solver step driver (same scheme as run.py; extra outputs for stress flux)
# ----------------------------------------------------------------------------
def moving_wall_bounce_back(f_pre, f, wall, u_wall):
    """Pre-streaming half-way bounce-back with Ladd moving-wall injection."""
    opp = OPPOSITE.to(f.device)
    c = C.to(f.device)
    w = W.to(f.device)
    f_new = torch.where(wall.unsqueeze(0), f_pre[opp], f)
    rho_w = torch.clamp(f_pre.sum(dim=0), min=1e-12)
    cu = c[:, 0].view(9, 1, 1) * u_wall.unsqueeze(0)
    injection = (2.0 * w.view(9, 1, 1) * rho_w.unsqueeze(0) * cu) / CS2
    return f_new + injection * wall.unsqueeze(0)


def run_case(nx, ny, U_lid, tau, steps, init="analytic", avg_steps=200, dtype="float32"):
    pdt = torch.float64 if dtype.endswith("64") else torch.float32
    H = ny - 2
    nu = CS2 * (tau - 0.5)

    wall = torch.zeros(ny, nx, dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True
    u_wall = torch.zeros(ny, nx, dtype=pdt)
    u_wall[-1, :] = U_lid

    if init == "analytic":
        yy = torch.arange(ny, dtype=pdt)
        u0 = (
            torch.clamp(U_lid * (yy - 0.5) / H, min=0.0, max=U_lid)
            .view(ny, 1)
            .expand(ny, nx)
            .clone()
        )
    elif init == "zero":
        u0 = torch.zeros((ny, nx), dtype=pdt)
    else:
        raise ValueError(init)
    u0[0, :] = 0.0
    u0[-1, :] = 0.0
    f = equilibrium(torch.ones((ny, nx), dtype=pdt), u0, torch.zeros((ny, nx), dtype=pdt))
    mass0 = float(f.double().sum().item())

    t0 = time.time()
    for _ in range(steps):
        f_pre = f.clone()
        f = collide_bgk(f, tau)
        f = moving_wall_bounce_back(f_pre, f, wall, u_wall)
        f = stream(f)
    elapsed = time.time() - t0

    prof_acc = torch.zeros(ny, dtype=torch.float64)
    flux_acc = torch.zeros(ny, dtype=torch.float64)
    c = C.to(torch.float64)
    for _ in range(avg_steps):
        f_pre = f.clone()
        f = collide_bgk(f, tau)
        f = moving_wall_bounce_back(f_pre, f, wall, u_wall)
        f = stream(f)
        rho_m, ux_m, uy_m = macroscopic(f)
        prof_acc += ux_m[:, 0].double()
        fd = f.double()
        # Non-equilibrium momentum flux Pi_xy^neq(y) = <sum_q f_q c_qx c_qy - rho ux uy>_x
        pi_xy = (fd * (c[:, 0] * c[:, 1]).view(9, 1, 1)).sum(
            dim=0
        ) - rho_m.double() * ux_m.double() * uy_m.double()
        flux_acc += pi_xy.mean(dim=1)
    prof_acc /= float(avg_steps)
    flux_acc /= float(avg_steps)

    mass1 = float(f.double().sum().item())
    u_num = prof_acc[1 : ny - 1].numpy()
    y_phys = np.arange(1, ny - 1, dtype=np.float64) - 0.5
    u_ana = U_lid * y_phys / H
    rel = np.abs(u_num - u_ana) / np.abs(u_ana + 1e-12)

    # Shear stress from raw populations (independent of any velocity-profile fit):
    #   BGK discrete stress sigma_xy = -(1 - 1/(2 tau)) * Pi_xy^neq
    #   (Krueger et al. 2017, eq. 3.36 / Ladd 1994); steady Couette has
    #   sigma_xy = tau_w = nu * du/dy, so tau_w_pop = (1 - 1/(2tau)) * <-Pi_xy^neq>.
    #   Steady homogeneous Couette requires Pi_xy^neq flat in y (constant stress).
    fluid_flux = flux_acc[1 : ny - 1].numpy()
    pref = 1.0 - 1.0 / (2.0 * tau)
    tau_w_flux = float(pref * (-np.mean(fluid_flux)))
    tau_w_flux_spread = float(
        np.max(np.abs(fluid_flux - np.mean(fluid_flux))) / abs(np.mean(fluid_flux))
    )

    return {
        "params": {
            "nx": nx,
            "ny": ny,
            "H": H,
            "U_lid": U_lid,
            "tau": tau,
            "nu": nu,
            "Re": U_lid * H / nu,
            "steps": steps,
            "avg_steps": avg_steps,
            "init": init,
            "dtype": dtype,
        },
        "max_rel_error": float(np.max(rel)),
        "mean_rel_error": float(np.mean(rel)),
        "l2_rel_error": float(np.linalg.norm(u_num - u_ana) / np.linalg.norm(u_ana)),
        "u_profile_slope_numerical": float((u_num[-1] - u_num[0]) / (y_phys[-1] - y_phys[0])),
        "wall_shear_stress_slope": float(nu * (u_num[-1] - u_num[0]) / (y_phys[-1] - y_phys[0])),
        "wall_shear_stress_flux": tau_w_flux,
        "wall_shear_stress_analytic": float(nu * U_lid / H),
        "flux_flatness_rel": tau_w_flux_spread,
        "mass_drift_total": (mass1 - mass0) / mass0,
        "elapsed_seconds": elapsed,
        "u_profile_numerical": u_num.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/couette_independent.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    out = {}
    t0 = time.time()

    # 1. baseline (spec parameters)
    out["baseline"] = run_case(32, 32, 0.1, 0.8, 2000, init="analytic")
    print("baseline max_rel_err=%.3e" % out["baseline"]["max_rel_error"], flush=True)

    # 2. IC independence from rest (H=30, nx=8; x-periodic & homogeneous)
    out["ic_zero"] = {}
    for s in (1000, 2000, 4000, 8000):
        r = run_case(8, 32, 0.1, 0.8, s, init="zero")
        out["ic_zero"][str(s)] = {
            k: r[k]
            for k in (
                "max_rel_error",
                "mean_rel_error",
                "l2_rel_error",
                "u_profile_slope_numerical",
                "elapsed_seconds",
            )
        }
        print("ic_zero steps=%d max_rel_err=%.3e" % (s, r["max_rel_error"]), flush=True)

    # 3. grid convergence (analytic IC, 4000 steps to settle discrete steady state)
    out["grid"] = {}
    for H in (30, 50, 70):
        r = run_case(8, H + 2, 0.1, 0.8, 4000, init="analytic")
        out["grid"][str(H)] = {
            k: r[k]
            for k in (
                "max_rel_error",
                "mean_rel_error",
                "l2_rel_error",
                "u_profile_slope_numerical",
                "elapsed_seconds",
            )
        }
        print("grid H=%d max_rel_err=%.3e" % (H, r["max_rel_error"]), flush=True)

    # 4. precision: float32 vs float64 mass drift
    r64 = run_case(32, 32, 0.1, 0.8, 2000, init="analytic", dtype="float64")
    out["precision"] = {
        "float32_mass_drift_total": out["baseline"]["mass_drift_total"],
        "float64_mass_drift_total": r64["mass_drift_total"],
        "float64_max_rel_error": r64["max_rel_error"],
    }
    print(
        "mass drift f32=%.3e f64=%.3e"
        % (
            out["precision"]["float32_mass_drift_total"],
            out["precision"]["float64_mass_drift_total"],
        ),
        flush=True,
    )

    # 5. independent wall-stress from momentum flux (baseline)
    b = out["baseline"]
    out["stress_crosscheck"] = {
        "tau_w_analytic": b["wall_shear_stress_analytic"],
        "tau_w_profile_slope": b["wall_shear_stress_slope"],
        "tau_w_population_flux": b["wall_shear_stress_flux"],
        "rel_err_slope_vs_analytic": abs(
            b["wall_shear_stress_slope"] - b["wall_shear_stress_analytic"]
        )
        / b["wall_shear_stress_analytic"],
        "rel_err_flux_vs_analytic": abs(
            b["wall_shear_stress_flux"] - b["wall_shear_stress_analytic"]
        )
        / b["wall_shear_stress_analytic"],
        "flux_flatness_rel": b["flux_flatness_rel"],
    }
    # also check the flux estimate for a grid-converged case
    out["total_elapsed_seconds"] = time.time() - t0

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("saved", args.out, "in %.1fs" % out["total_elapsed_seconds"])


if __name__ == "__main__":
    main()
