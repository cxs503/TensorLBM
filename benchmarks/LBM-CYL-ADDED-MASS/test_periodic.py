#!/usr/bin/env python
"""Test periodic domain without cylinder."""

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


def run_periodic_domain(
    L_box_x: int = 64,
    L_box_y: int = 64,
    tau: float = 1.0,
    steps: int = 100,
    u_in: float = 0.01,
    device: str = "cpu",
) -> dict:
    """Run a periodic domain without cylinder."""
    dev = torch.device(device)

    # Domain size (square box)
    nx = L_box_x
    ny = L_box_y

    # Initial condition (fluid at rest)
    rho0 = torch.ones((ny, nx), device=dev)
    ux0 = torch.full((ny, nx), u_in, device=dev)
    uy0 = torch.zeros((ny, nx), device=dev)
    f = equilibrium(rho0, ux0, uy0, device=dev)

    # Storage
    converged = True

    # Simulation
    for step in range(1, steps + 1):
        # Collision
        f = collide_bgk(f, tau=tau)

        # Streaming
        f = stream(f)

        # Check for NaN
        if torch.isnan(f).any():
            print(f"  NaN detected at step {step}")
            converged = False
            break

    return {"converged": converged}


def main():
    print("Running periodic domain test ...")
    try:
        r = run_periodic_domain(
            L_box_x=64,
            L_box_y=64,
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
