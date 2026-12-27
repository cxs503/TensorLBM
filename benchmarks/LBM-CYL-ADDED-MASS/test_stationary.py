#!/usr/bin/env python
"""Test stationary cylinder in channel."""

from __future__ import annotations

import os
import sys

import torch

# Ensure src/ is importable
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorlbm.boundaries import (
    apply_simple_channel_boundaries,
    bounce_back_cells,
    cylinder_mask,
    make_channel_wall_mask,
)
from tensorlbm.d2q9 import C, W, equilibrium
from tensorlbm.solver import collide_bgk, stream


def run_stationary_cylinder(
    R: int = 8,
    L_box_x: int = 160,
    L_box_y: int = 64,
    tau: float = 0.6,
    steps: int = 100,
    u_in: float = 0.08,
    device: str = "cpu",
) -> dict:
    """Run a stationary cylinder in a channel."""
    dev = torch.device(device)

    # Domain size (channel with cylinder at center)
    nx = L_box_x
    ny = L_box_y
    cx_obs, cy_obs = nx * 0.25, ny * 0.5

    # Geometry
    obstacle = cylinder_mask(nx, ny, cx_obs, cy_obs, R, device=dev)
    wall_mask = make_channel_wall_mask(ny, nx, obstacle, device=dev)

    # Initial condition (fluid at rest)
    rho0 = torch.ones((ny, nx), device=dev)
    ux0 = torch.zeros((ny, nx), device=dev)
    uy0 = torch.zeros((ny, nx), device=dev)
    f = equilibrium(rho0, ux0, uy0, device=dev)
    f[:, obstacle] = 0.0

    # Storage
    converged = True

    # Simulation
    for step in range(1, steps + 1):
        # Collision
        f = collide_bgk(f, tau=tau)

        # Streaming
        f = stream(f)

        # Boundary conditions
        f = apply_simple_channel_boundaries(
            f, u_in=u_in, wall_mask=wall_mask, obstacle_mask=obstacle
        )

        # Check for NaN
        if torch.isnan(f).any():
            print(f"  NaN detected at step {step}")
            converged = False
            break

    return {"converged": converged}


def main():
    print("Running stationary cylinder test ...")
    try:
        r = run_stationary_cylinder(
            R=8,
            L_box_x=160,
            L_box_y=64,
            tau=0.6,
            steps=100,
            u_in=0.08,
            device="cpu",
        )
        print(f"  converged = {r['converged']}")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
