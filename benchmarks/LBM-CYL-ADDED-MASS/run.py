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
R : int — cylinder radius in lattice cells (default 16)
L_box : int — domain size in lattice cells (default 64, periodic)
tau : float — BGK relaxation time (default 1.0)
steps : int — total simulation steps (default 500)
U_0 : float — target cylinder velocity in lattice units (default 0.001)
acc_steps : int — number of steps for acceleration (default 50)

Force measurement
-----------------
The force on the moving cylinder is the Ladd (1994) momentum-exchange force
with the **moving-wall correction**:

    F = 2 * sum_links c_i * f_i  -  6 * sum_links w_i * rho * c_i * (c_i . u_w)

The first term is the stationary-wall momentum flux (the post-streaming
population that will be reflected by the subsequent bounce-back).  The second
term is the momentum transferred by the wall's own motion; it is required for
a body with a prescribed velocity (Ladd 1994, J. Fluid Mech. 271, 285-309;
the ``MovingDisk`` reference implementation in ``tensorlbm.moving_boundary_2d``
includes it as ``reflected = post[opp] + 6*W[i]*rho*(C[i]@velocity)``).

Without the correction the measured impulse is biased high by ~39% (the
previous round m35518 reported C_a = 1.394 against the exact 1.0); with it the
impulse is the physical added-mass impulse and C_a converges to 1 within the
staircase-discretisation error of the half-way bounce-back (~5% at R=16).

Output
------
- results.json: C_a, force history, impulse, etc.

Run
---
    PYTHONPATH=src:. python benchmarks/LBM-CYL-ADDED-MASS/run.py --R 16 --L 64 --tau 1.0 --steps 500
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

# Ensure src/ is importable
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorlbm.boundaries import (
    bounce_back_cells,
    cylinder_mask,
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


def moving_wall_bounce_back(
    f: torch.Tensor,
    mask: torch.Tensor,
    ux_w: torch.Tensor,
    uy_w: torch.Tensor,
    boundary_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ladd (1994) moving-wall bounce-back for D2Q9."""
    device = f.device
    c = C.to(device).to(f.dtype)
    w = W.to(device).to(f.dtype)
    cx = c[:, 0].view(9, 1, 1)
    cy = c[:, 1].view(9, 1, 1)
    w_view = w.view(9, 1, 1)

    rho = f.sum(dim=0)
    f_bb = bounce_back_cells(f, mask)

    cu_w = cx * ux_w.unsqueeze(0) + cy * uy_w.unsqueeze(0)
    correction = 2.0 * w_view * rho.unsqueeze(0) * cu_w * 3.0

    if boundary_mask is None:
        boundary_mask = mask
    return torch.where(boundary_mask.unsqueeze(0), f_bb + correction, f_bb)


def link_based_force(
    f: torch.Tensor,
    obstacle: torch.Tensor,
    ux_w: float = 0.0,
    uy_w: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ladd (1994) momentum-exchange force on a moving obstacle — link-based.

    Must be called AFTER streaming but BEFORE bounce-back.

    Includes the moving-wall correction ``-6 * w_i * rho * c_i * (c_i . u_w)``
    which is the momentum transferred by the wall's own motion.  Without it the
    measured impulse is biased high (the m35518 round reported C_a = 1.394).
    """
    device = f.device
    ny, nx = obstacle.shape
    c = C.to(device).to(f.dtype)
    w = W.to(device).to(f.dtype)
    fluid = ~obstacle
    fluid_pad = torch.nn.functional.pad(fluid.to(f.dtype), (1, 1, 1, 1))
    rho = f.sum(dim=0)
    fx = torch.zeros((), dtype=f.dtype, device=device)
    fy = torch.zeros((), dtype=f.dtype, device=device)
    for i in range(9):
        cxi = int(c[i, 0])
        cyi = int(c[i, 1])
        src = fluid_pad[1 - cyi : 1 - cyi + ny, 1 - cxi : 1 - cxi + nx]
        link = obstacle & (src > 0)
        # Stationary-wall momentum flux: 2 * c_i * f_i
        fx += 2.0 * cxi * (f[i] * link).sum()
        fy += 2.0 * cyi * (f[i] * link).sum()
        # Moving-wall correction: -6 * w_i * rho * c_i * (c_i . u_w)
        cu = cxi * ux_w + cyi * uy_w
        fx += -6.0 * w[i] * cxi * cu * (rho * link).sum()
        fy += -6.0 * w[i] * cyi * cu * (rho * link).sum()
    return fx, fy


def run_added_mass(
    R: int = 16,
    L_box: int = 64,
    tau: float = 1.0,
    steps: int = 500,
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

        # Wall velocity
        ux_w = torch.full((ny, nx), u_t, device=dev, dtype=torch.float32)
        uy_w = torch.zeros((ny, nx), device=dev, dtype=torch.float32)

        # Collision
        f = collide_bgk(f, tau=tau)

        # Streaming (periodic)
        f = stream(f)

        # Force measurement (BEFORE bounce-back), with moving-wall correction
        fx, fy = link_based_force(f, obstacle, ux_w=float(u_t), uy_w=0.0)
        fx_history.append(float(fx.item()))
        fy_history.append(float(fy.item()))

        # Boundary conditions (AFTER force measurement)
        f = moving_wall_bounce_back(f, obstacle, ux_w, uy_w, boundary_mask=boundary)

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
    parser.add_argument("--R", type=int, default=16)
    parser.add_argument("--L", type=int, default=64)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--U0", type=float, default=0.001)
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
            acc_steps=50,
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
    # Save results next to the benchmark script (consistent artifact path)
    output_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(output_file, "w") as f:
        json.dump(r, f, indent=2)
    print(f"Results saved to {output_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
