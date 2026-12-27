#!/usr/bin/env python
"""Test stationary cylinder in periodic domain."""

from __future__ import annotations

import os
import sys

import torch

# Ensure src/ is importable
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorlbm.d2q9 import C, W, OPPOSITE, equilibrium, macroscopic
from tensorlbm.solver import collide_bgk, stream


def bounce_back_cells(f: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Bounce-back reflection on selected cells (obstacle/walls)."""
    opp = OPPOSITE.to(f.device)
    # f shape: (9, ny, nx), mask shape: (ny, nx)
    # We need to broadcast mask to (1, ny, nx)
    return torch.where(mask.unsqueeze(0), f[opp], f)


def compute_obstacle_forces(f: torch.Tensor, obstacle_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Momentum-exchange drag and lift forces on a stationary obstacle."""
    c = C.to(dtype=f.dtype, device=f.device)
    cx = c[:, 0].view(9, 1, 1)
    cy = c[:, 1].view(9, 1, 1)
    f_solid = f * obstacle_mask.unsqueeze(0)
    fx = 2.0 * (cx * f_solid).sum()
    fy = 2.0 * (cy * f_solid).sum()
    return fx, fy


def cylinder_mask(nx: int, ny: int, cx: float, cy: float, radius: float, device: torch.device) -> torch.Tensor:
    """Boolean mask for circular obstacle in a 2D grid."""
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=device, dtype=torch.float32),
        torch.arange(nx, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2


def run_stationary_cylinder(
    R: int = 8,
    L_box_x: int = 128,
    L_box_y: int = 128,
    tau: float = 1.0,
    steps: int = 100,
    u_in: float = 0.01,
    device: str = "cpu",
) -> dict:
    """Run a stationary cylinder in a periodic domain."""
    dev = torch.device(device)

    # Domain size (square box with cylinder at center)
    nx = L_box_x
    ny = L_box_y
    cx_obs, cy_obs = nx * 0.5, ny * 0.5

    # Geometry
    obstacle = cylinder_mask(nx, ny, cx_obs, cy_obs, R, device=dev)

    # Initial condition (fluid at rest)
    rho0 = torch.ones((ny, nx), device=dev)
    ux0 = torch.full((ny, nx), u_in, device=dev)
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
        f = bounce_back_cells(f, obstacle)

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
            L_box_x=128,
            L_box_y=128,
            tau=1.0,
            steps=100,
            u_in=0.01,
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
