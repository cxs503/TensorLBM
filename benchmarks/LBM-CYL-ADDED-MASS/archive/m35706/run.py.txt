#!/usr/bin/env python
"""LBM-CYL-ADDED-MASS: 2D cylinder added mass in inviscid potential flow.

Physics
-------
A 2D circular cylinder is impulsively started from rest to a constant velocity
U_0 in the x-direction. The added-mass coefficient C_a = m_added / (rho * pi * R^2)
is measured from the force-impulse integral during the acceleration phase and
compared to the exact potential-flow (doublet) value C_a = 1.

Parameters
----------
R : int — cylinder radius in lattice cells (default 8)
L_box : int — domain size in lattice cells (default 128, non-singular)
tau : float — BGK relaxation time (default 10.0, inviscid limit)
steps : int — total simulation steps (default 2000)
U_0 : float — target cylinder velocity in lattice units (default 0.001)
acc_steps : int — number of steps for acceleration (default 50)

Force measurement
-----------------
Ladd (1994) momentum-exchange force on the solid-fluid interface links:

    F_x = 2 * Σ_links c_x * f_i

This counts only the links whose source cell (the cell that streamed into the
solid in direction i) is a fluid cell. No moving-wall correction is applied —
the bounce-back rule itself (bounce_back_moving_wall) accounts for the wall
motion, and the force gauge measures only the momentum flux.

Reference: tensorlbm/rotating_cylinder.py::link_based_force

Output
------
- results.json: C_a, force history, impulse, etc.
- force_history.png: Force vs time plot

Run
---
    PYTHONPATH=src:. python benchmarks/LBM-CYL-ADDED-MASS/run.py --R 8 --L 128 --tau 10.0 --steps 2000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Ensure src/ is importable
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorlbm.boundary.boundaries import (
    cylinder_mask,
    bounce_back_moving_wall,
)
from tensorlbm.d2q9 import C, W, equilibrium
from tensorlbm.solver import collide_bgk, stream


def compute_boundary_mask(obstacle: torch.Tensor) -> torch.Tensor:
    """Solid cells with at least one fluid neighbour (8-neighbour stencil)."""
    fluid = ~obstacle
    boundary = torch.zeros_like(obstacle)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = torch.roll(fluid, shifts=(dy, dx), dims=(0, 1))
            boundary |= obstacle & shifted
    return boundary


def link_based_force(
    f: torch.Tensor,
    obstacle: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ladd (1994) momentum-exchange force on a moving obstacle — link-based.

    Counts only the links whose source cell (the cell that streamed into the
    solid in direction i) is a fluid cell. No moving-wall correction.

    Reference: tensorlbm/rotating_cylinder.py::link_based_force
    """
    device = f.device
    ny, nx = obstacle.shape
    c = C.to(device).to(f.dtype)
    fluid = ~obstacle
    fluid_pad = torch.nn.functional.pad(fluid.to(f.dtype), (1, 1, 1, 1))
    fx = torch.zeros((), dtype=f.dtype, device=device)
    fy = torch.zeros((), dtype=f.dtype, device=device)
    for i in range(9):
        cxi = int(c[i, 0])
        cyi = int(c[i, 1])
        src = fluid_pad[1 - cyi : 1 - cyi + ny, 1 - cxi : 1 - cxi + nx]
        link = obstacle & (src > 0)
        fx += 2.0 * cxi * (f[i] * link).sum()
        fy += 2.0 * cyi * (f[i] * link).sum()
    return fx, fy


def run_added_mass(
    R: int = 8,
    L_box: int = 128,
    tau: float = 10.0,
    steps: int = 2000,
    U_0: float = 0.001,
    acc_steps: int = 50,
    device: str = "cpu",
) -> dict:
    """Run the impulsively started cylinder case."""
    dev = torch.device(device)

    # Domain size (periodic box)
    nx = L_box
    ny = L_box
    cx_obs, cy_obs = nx * 0.5, ny * 0.5

    # Geometry
    obstacle = cylinder_mask(nx, ny, cx_obs, cy_obs, R, device=dev)
    boundary = compute_boundary_mask(obstacle)

    # Initial condition (fluid at rest)
    rho0 = torch.ones((ny, nx), device=dev)
    ux0 = torch.zeros((ny, nx), device=dev)
    uy0 = torch.zeros((ny, nx), device=dev)
    f = equilibrium(rho0, ux0, uy0, device=dev)
    # Set f on obstacle to equilibrium (critical for stability)
    f[:, obstacle] = equilibrium(rho0, ux0, uy0, device=dev)[:, obstacle]

    # Storage
    fx_history = []
    fy_history = []
    converged = True

    # Simulation
    for step in range(1, steps + 1):
        # Prescribed cylinder velocity (impulsive start)
        if step <= acc_steps:
            u_t = U_0 * (step / acc_steps)
        else:
            u_t = U_0

        # Collision
        f = collide_bgk(f, tau=tau)

        # Streaming (periodic)
        f = stream(f)

        # Force measurement (BEFORE bounce-back), link-based, NO moving-wall correction
        fx, fy = link_based_force(f, obstacle)
        fx_history.append(float(fx.item()))
        fy_history.append(float(fy.item()))

        # Boundary conditions (AFTER force measurement)
        f = bounce_back_moving_wall(f, obstacle, (float(u_t), 0.0))

        # Check for NaN
        if torch.isnan(f).any():
            print(f"  NaN detected at step {step}")
            converged = False
            break

    # Compute impulse during acceleration phase
    impulse_x = sum(fx_history[:acc_steps])  # dt=1 in lattice units
    impulse_y = sum(fy_history[:acc_steps])

    # Added mass coefficient: C_a = |impulse| / (rho * pi * R^2 * U_0)
    # rho = 1 in lattice units
    displaced_mass = math.pi * R**2
    C_a_x = impulse_x / (displaced_mass * U_0) if displaced_mass * U_0 != 0 else 0.0
    C_a_y = impulse_y / (displaced_mass * U_0) if displaced_mass * U_0 != 0 else 0.0
    C_a = abs(C_a_x)  # We expect C_a_x ~ -1 (force opposes motion), C_a_y ~ 0

    result = {
        "R": R,
        "L_box": L_box,
        "tau": tau,
        "steps": steps,
        "U_0": U_0,
        "acc_steps": acc_steps,
        "nx": nx,
        "ny": ny,
        "radius": R,
        "impulse_x": impulse_x,
        "impulse_y": impulse_y,
        "displaced_mass": displaced_mass,
        "C_a_x": C_a_x,
        "C_a_y": C_a_y,
        "C_a": C_a,
        "ref_C_a": 1.0,
        "rel_error": abs(C_a - 1.0),
        "converged": converged,
        "fx_history": fx_history,
        "fy_history": fy_history,
    }

    return result


def main():
    parser = argparse.ArgumentParser(description="LBM-CYL-ADDED-MASS benchmark")
    parser.add_argument("--R", type=int, default=8)
    parser.add_argument("--L", type=int, default=128)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--U0", type=float, default=0.001)
    parser.add_argument("--acc-steps", type=int, default=50)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    print(
        f"Running LBM-CYL-ADDED-MASS benchmark (R={args.R}, L={args.L}, tau={args.tau}, steps={args.steps}) ..."
    )
    try:
        r = run_added_mass(
            R=args.R,
            L_box=args.L,
            tau=args.tau,
            steps=args.steps,
            U_0=args.U0,
            acc_steps=args.acc_steps,
            device=args.device,
        )
        print(f"  C_a = {r['C_a']:.6f} (ref = 1.0)")
        print(f"  rel_error = {r['rel_error']:.6f}")
        print(f"  converged = {r['converged']}")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        r = {"error": str(e)}

    # Save results
    output_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(output_file, "w") as f:
        json.dump(r, f, indent=2)
    print(f"Results saved to {output_file}")

    # Generate force history plot
    if "fx_history" in r and r["fx_history"]:
        fig, ax = plt.subplots(figsize=(10, 4))
        steps_arr = np.arange(1, len(r["fx_history"]) + 1)
        ax.plot(steps_arr, r["fx_history"], "b-", label="F_x", linewidth=0.8)
        ax.plot(steps_arr, r["fy_history"], "r-", label="F_y", linewidth=0.8)
        ax.axvline(x=args.acc_steps, color="gray", linestyle="--", alpha=0.5, label="acc end")
        ax.set_xlabel("Step")
        ax.set_ylabel("Force (lattice units)")
        ax.set_title(f"LBM-CYL-ADDED-MASS: Force history (R={args.R}, L={args.L})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plot_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_history.png")
        fig.savefig(plot_file, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"Plot saved to {plot_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
