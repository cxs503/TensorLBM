#!/usr/bin/env python3
"""LBM-CONSERVATION-PERIODIC-TGV -- driver (one-key reproducible).

D2Q9 BGK Taylor-Green vortex decay in a doubly-periodic box.
Verifies that total mass and total momentum are conserved to machine precision.

Usage:
  PYTHONPATH=src python3 benchmarks/LBM-CONSERVATION-PERIODIC-TGV/run.py \
      --N 64 --Re 100 --steps 1000 --out runs/conservation_tgv.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from tensorlbm import LBMSimulation


def tgv_initial_condition(
    nx: int, ny: int, u0: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Taylor-Green vortex initial condition.

    Args:
        nx: Number of grid points in x.
        ny: Number of grid points in y.
        u0: Characteristic velocity amplitude.
        device: Torch device.

    Returns:
        rho: Density field (ny, nx).
        u: Velocity field (ny, nx, 2).
    """
    # Grid is built in float64 (the working precision of this benchmark) so that
    # the TGV's zero-mean-momentum property holds to machine precision -- a
    # float32 grid breaks the sin/cos symmetry at the ~1e-6 level.
    x = torch.linspace(0, 1, nx, dtype=torch.float64, device=device)
    y = torch.linspace(0, 1, ny, dtype=torch.float64, device=device)
    xx, yy = torch.meshgrid(x, y, indexing="ij")

    rho = torch.ones((ny, nx), dtype=torch.float64, device=device)
    u = torch.zeros((ny, nx, 2), dtype=torch.float64, device=device)
    u[..., 0] = -u0 * torch.sin(math.pi * xx) * torch.cos(math.pi * yy)
    u[..., 1] = u0 * torch.cos(math.pi * xx) * torch.sin(math.pi * yy)

    return rho, u


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--Re", type=float, default=100.0)
    ap.add_argument("--U0", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", type=str, default="runs/conservation_tgv.json")
    args = ap.parse_args()

    torch.set_num_threads(1)
    DT = torch.float64

    # Compute tau from Re
    # nu = U0 * L / Re, L = N (domain size in lattice units)
    nu = args.U0 * args.N / args.Re
    tau = 3.0 * nu + 0.5

    print(f"Params: N={args.N}, Re={args.Re}, U0={args.U0}, steps={args.steps}")
    print(f"Computed: nu={nu:.6f}, tau={tau:.6f}")

    # Initialize simulation
    sim = LBMSimulation(nx=args.N, ny=args.N, tau=tau, device="cpu")
    sim.f = sim.f.to(dtype=DT)

    # Set TGV initial condition
    rho0, u0 = tgv_initial_condition(args.N, args.N, args.U0, sim.f.device)
    from tensorlbm.lattice import equilibrium

    sim.f = equilibrium(rho0, u0)

    # Compute initial mass and momentum
    rho_init, u_init = sim.macroscopic()
    mass_init = float(rho_init.sum())
    momentum_init_x = float((rho_init * u_init[..., 0]).sum())
    momentum_init_y = float((rho_init * u_init[..., 1]).sum())
    momentum_init = torch.tensor([momentum_init_x, momentum_init_y])

    print(f"Initial mass: {mass_init:.15f}")
    print(f"Initial momentum: ({momentum_init_x:.15e}, {momentum_init_y:.15e})")

    # Run simulation
    for k in range(args.steps):
        sim.step()
        if (k + 1) % 100 == 0:
            rho, u = sim.macroscopic()
            mass = float(rho.sum())
            mom_x = float((rho * u[..., 0]).sum())
            mom_y = float((rho * u[..., 1]).sum())
            print(f"Step {k + 1}: mass={mass:.15f}, mom=({mom_x:.15e}, {mom_y:.15e})")

    # Final mass and momentum
    rho_final, u_final = sim.macroscopic()
    mass_final = float(rho_final.sum())
    momentum_final_x = float((rho_final * u_final[..., 0]).sum())
    momentum_final_y = float((rho_final * u_final[..., 1]).sum())
    momentum_final = torch.tensor([momentum_final_x, momentum_final_y])

    # Compute drifts
    mass_drift = abs(mass_final - mass_init) / abs(mass_init)
    momentum_drift_x = abs(momentum_final_x - momentum_init_x)
    momentum_drift_y = abs(momentum_final_y - momentum_init_y)
    momentum_drift = torch.tensor([momentum_drift_x, momentum_drift_y]).norm().item()

    print(f"\nFinal mass: {mass_final:.15f}")
    print(f"Final momentum: ({momentum_final_x:.15e}, {momentum_final_y:.15e})")
    print(f"Mass drift (rel): {mass_drift:.15e}")
    print(f"Momentum drift (abs): {momentum_drift:.15e}")

    # Verdict
    tol = 1e-10
    mass_pass = mass_drift <= tol
    momentum_pass = momentum_drift <= tol

    out = {
        "case": "LBM-CONSERVATION-PERIODIC-TGV",
        "params": {
            "N": args.N,
            "Re": args.Re,
            "U0": args.U0,
            "steps": args.steps,
            "tau": tau,
            "nu": nu,
            "dtype": "float64",
        },
        "got": {
            "mass_drift_rel": mass_drift,
            "momentum_drift_abs": momentum_drift,
            "mass_init": mass_init,
            "mass_final": mass_final,
            "momentum_init": momentum_init.tolist(),
            "momentum_final": momentum_final.tolist(),
        },
        "ref": {
            "mass_drift_rel": 0.0,
            "momentum_drift_abs": 0.0,
        },
        "tolerance": {
            "rel_tol": tol,
        },
        "verdict": {
            "mass_conservation": {
                "got": mass_drift,
                "ref": 0.0,
                "tol": tol,
                "pass": mass_pass,
            },
            "momentum_conservation": {
                "got": momentum_drift,
                "ref": 0.0,
                "tol": tol,
                "pass": momentum_pass,
            },
            "overall": "PASS" if (mass_pass and momentum_pass) else "FAIL",
        },
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nVerdict: {out['verdict']['overall']}")
    print(f"Written: {args.out}")


if __name__ == "__main__":
    main()
