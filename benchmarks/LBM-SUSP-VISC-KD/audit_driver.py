#!/usr/bin/env python3
"""Independent-review driver for LBM-SUSP-VISC-KD (mission m35587).

Runs the pure-fluid control ONCE, then a set of suspension points reusing that
control, so the expensive pure run is not repeated per point.  Every physical
setting is identical to run.py / case.json (grid 48x48x57, nu=0.1, u_wall=0.02,
D3Q19, mem_sum, wall_band=4, n_warmup=100, sample_every=25, wall_margin=7,
min_gap=1.0).  This is a compute-efficiency wrapper, NOT a config change.

Usage:
    python audit_driver.py --phi 0.10,0.20,0.005,0.01,0.02,0.05 \
        --seed 1 --r 5.0 --steps 1400 --grid 48,48,57 --output out.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tensorlbm.ice_suspension_rheology.couette import ShearCell, ShearCellConfig
from tensorlbm.ice_suspension_rheology.shapes import (
    measure_effective_fraction,
    place_particles,
)


def krieger_dougherty(phi, phi_m=0.63, intrinsic_viscosity=2.5):
    if phi >= phi_m:
        return float("inf")
    return (1.0 - phi / phi_m) ** (-intrinsic_viscosity * phi_m)


def einstein_dilute(phi, intrinsic_viscosity=2.5):
    return 1.0 + intrinsic_viscosity * phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phi", type=str, required=True, help="comma list of target phi")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--r", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--grid", type=str, default="48,48,57")
    ap.add_argument("--u-wall", type=float, default=0.02)
    ap.add_argument("--nu", type=float, default=0.1)
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()

    nx, ny, nz = map(int, args.grid.split(","))
    phi_list = [float(x) for x in args.phi.split(",") if x.strip()]

    cfg = ShearCellConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        nu=args.nu,
        u_wall=args.u_wall,
        dtype="float32",
        device="cpu",
        force_variant="mem_sum",
    )

    out = {
        "config": {
            "grid": [nx, ny, nz],
            "nu": args.nu,
            "u_wall": args.u_wall,
            "steps": args.steps,
            "seed": args.seed,
            "radius": args.r,
            "lattice": "D3Q19",
            "force_variant": "mem_sum",
            "wall_band": 4,
            "n_warmup": 100,
            "sample_every": 25,
            "wall_margin": 7,
            "min_gap": 1.0,
        },
        "pure": None,
        "points": [],
    }

    # ---- pure-fluid control (once) -------------------------------------
    t0 = time.time()
    print(f"[pure] grid={nx}x{ny}x{nz} steps={args.steps} ...", flush=True)
    pure_cell = ShearCell(cfg, particles=[], wall_band=4)
    pr = pure_cell.run(n_steps=args.steps, n_warmup=100, sample_every=25)
    tau_pure = pr["tau_corrected"]
    gdot_pure = pr["gamma_dot_measured"]
    r2_pure = pr["profile_r2"]
    out["pure"] = {
        "tau_corrected": tau_pure,
        "gamma_dot_measured": gdot_pure,
        "profile_r2": r2_pure,
        "gamma_dot_nominal": pr["gamma_dot_nominal"],
        "eta_eff_over_nu": pr["eta_eff"] / args.nu,
        "wall_time_s": round(time.time() - t0, 1),
    }
    print(
        f"[pure] tau={tau_pure:.6e} gdot={gdot_pure:.6e} R2={r2_pure:.6f} "
        f"eta_eff/nu={pr['eta_eff'] / args.nu:.5f} ({out['pure']['wall_time_s']}s)",
        flush=True,
    )

    # ---- suspension points ---------------------------------------------
    for phi in phi_list:
        t0 = time.time()
        print(f"\n[susp] phi_target={phi} seed={args.seed} r={args.r} ...", flush=True)
        particles = place_particles(
            nx=nx,
            ny=ny,
            nz=nz,
            phi_target=phi,
            radius=args.r,
            shape="sphere",
            seed=args.seed,
            wall_margin=7,
            min_gap=1.0,
            max_attempts=200000,
        )
        achieved_phi = measure_effective_fraction(particles)
        cell = ShearCell(cfg, particles=particles, wall_band=4)
        sr = cell.run(n_steps=args.steps, n_warmup=100, sample_every=25)
        tau_susp = sr["tau_corrected"]
        gdot_susp = sr["gamma_dot_measured"]
        r2_susp = sr["profile_r2"]
        if tau_pure == 0 or gdot_pure == 0 or np.isnan(tau_pure) or np.isnan(gdot_pure):
            print("  ERROR: pure control invalid", flush=True)
            continue
        eta_r = (tau_susp / tau_pure) * (gdot_pure / gdot_susp)
        pt = {
            "phi_target": phi,
            "phi_achieved": achieved_phi,
            "n_particles": len(particles),
            "tau_pure": tau_pure,
            "tau_susp": tau_susp,
            "gdot_pure": gdot_pure,
            "gdot_susp": gdot_susp,
            "r2_pure": r2_pure,
            "r2_susp": r2_susp,
            "eta_r": eta_r,
            "eta_r_einstein": einstein_dilute(achieved_phi),
            "eta_r_kd": krieger_dougherty(achieved_phi),
            "wall_time_s": round(time.time() - t0, 1),
        }
        out["points"].append(pt)
        print(
            f"  phi_ach={achieved_phi:.6f} n={len(particles)} "
            f"tau_s={tau_susp:.6e} gdot_s={gdot_susp:.6e} R2={r2_susp:.6f}",
            flush=True,
        )
        print(
            f"  eta_r={eta_r:.5f}  einstein={pt['eta_r_einstein']:.5f} "
            f"kd={pt['eta_r_kd']:.5f} ({pt['wall_time_s']}s)",
            flush=True,
        )

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.output} ({len(out['points'])} points)", flush=True)


if __name__ == "__main__":
    main()
