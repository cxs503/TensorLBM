#!/usr/bin/env python
"""Oscillating cylinder Stokes — root cause separation DOE.

Physics
-------
A circular cylinder oscillates in a viscous fluid with prescribed velocity
U(t) = U_m sin(ωt).  The force on the cylinder is decomposed into:
  - Viscous drag (skin friction)
  - Inertial drag (added mass)
  - Pressure drag

Parameters
----------
D : int — cylinder diameter in lattice cells {16, 24, 32}
KC : float — Keulegan–Carpenter number {0.5, 1, 2}
β : float — Womersley number {20, 100}

DOE matrix: 3 × 3 × 2 = 18 cases.

Output
------
- Force time series (Fx, Fy)
- Velocity time series (probe)
- Root cause separation metrics

Run
---
    PYTHONPATH=src python examples/oscillating_cylinder_stokes.py --device cpu
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch

# Ensure src/ is importable
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorlbm.d2q9 import C, W, equilibrium, macroscopic
from tensorlbm.solver import collide_bgk, stream
from tensorlbm.boundaries import (
    apply_simple_channel_boundaries,
    bounce_back_cells,
    cylinder_mask,
    make_channel_wall_mask,
)


def oscillating_wall_velocity(
    obstacle_mask: torch.Tensor,
    cx: float,
    cy: float,
    u_t: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prescribed oscillating wall velocity."""
    device = obstacle_mask.device
    ny, nx = obstacle_mask.shape
    ux_w = torch.full((ny, nx), u_t, device=device, dtype=torch.float32)
    uy_w = torch.zeros((ny, nx), device=device, dtype=torch.float32)
    return ux_w, uy_w


def moving_wall_bounce_back(
    f: torch.Tensor,
    mask: torch.Tensor,
    ux_w: torch.Tensor,
    uy_w: torch.Tensor,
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

    return torch.where(mask.unsqueeze(0), f_bb + correction, f_bb)


def compute_force_momentum_exchange(
    f: torch.Tensor,
    obstacle: torch.Tensor,
    ux_w: torch.Tensor,
    uy_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ladd (1994) momentum-exchange force on a moving obstacle."""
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

        fx += 2.0 * cxi * (f[i] * link).sum()
        fy += 2.0 * cyi * (f[i] * link).sum()

        cu_w = cxi * ux_w + cyi * uy_w
        fx += 2.0 * w[i] * (rho * cu_w * link).sum() * 3.0
        fy += 2.0 * w[i] * (rho * cu_w * link).sum()

    return fx, fy


def run_oscillating_cylinder(
    D: int,
    KC: float,
    beta: float,
    steps: int = 2000,
    warmup: int = 500,
    device: str = "cpu",
) -> dict:
    """Run a single oscillating cylinder case."""
    dev = torch.device(device)

    # Physical parameters
    # KC = U_m T / D = U_m (2π/ω) / D
    # β = D/2 √(ω/ν)
    # Re_A = U_m D / ν = 4 KC β²
    
    # For LBM stability, tau = 3*nu + 0.5 must be > 0.5
    # We set tau = 0.6 (moderately stable) and solve for U_m
    # tau = 3*nu + 0.5 = 0.6 => nu = 1/30 = 0.0333
    # nu = U_m * D / Re_A => U_m = nu * Re_A / D
    # U_m = 0.0333 * 4 * KC * beta^2 / D
    
    tau_target = 0.6
    nu = (tau_target - 0.5) / 3.0  # 0.0333
    Re_A = 4.0 * KC * beta**2
    U_m = nu * Re_A / D
    omega = U_m / (KC * D)
    T = 2.0 * math.pi / omega

    tau = 3.0 * nu + 0.5

    # Domain size
    nx = int(10 * D)
    ny = int(4 * D)
    cx_obs, cy_obs = nx * 0.25, ny * 0.5
    radius = D / 2.0

    # Geometry
    obstacle = cylinder_mask(nx, ny, cx_obs, cy_obs, radius, device=dev)
    wall_mask = make_channel_wall_mask(ny, nx, obstacle, device=dev)

    # Initial condition
    rho0 = torch.ones((ny, nx), device=dev)
    ux0 = torch.zeros((ny, nx), device=dev)
    uy0 = torch.zeros((ny, nx), device=dev)
    f = equilibrium(rho0, ux0, uy0, device=dev)
    f[:, obstacle] = 0.0

    # Storage
    fx_history = []
    fy_history = []
    converged = True

    # Simulation
    for step in range(1, steps + 1):
        # Prescribed oscillating velocity
        u_t = U_m * math.sin(omega * step)

        # Wall velocity
        ux_w, uy_w = oscillating_wall_velocity(obstacle, cx_obs, cy_obs, u_t)

        # Collision
        f = collide_bgk(f, tau=tau)

        # Streaming
        f = stream(f)

        # Boundary conditions
        f = moving_wall_bounce_back(f, obstacle, ux_w, uy_w)
        f = apply_simple_channel_boundaries(f, u_in=0.0, wall_mask=wall_mask, obstacle_mask=obstacle)

        # Check for NaN
        if torch.isnan(f).any():
            print(f"  NaN detected at step {step}")
            converged = False
            break

        # Force measurement
        if step > warmup:
            fx, fy = compute_force_momentum_exchange(f, obstacle, ux_w, uy_w)
            fx_history.append(float(fx.item()))
            fy_history.append(float(fy.item()))

    # Compute statistics
    fx_mean = sum(fx_history) / len(fx_history) if fx_history else 0.0
    fy_mean = sum(fy_history) / len(fy_history) if fy_history else 0.0
    fx_rms = math.sqrt(sum(f**2 for f in fx_history) / len(fx_history)) if fx_history else 0.0
    fy_rms = math.sqrt(sum(f**2 for f in fy_history) / len(fy_history)) if fy_history else 0.0

    result = {
        "D": D,
        "KC": KC,
        "beta": beta,
        "U_m": U_m,
        "Re_A": Re_A,
        "nu": nu,
        "omega": omega,
        "T": T,
        "tau": tau,
        "nx": nx,
        "ny": ny,
        "radius": radius,
        "steps": steps,
        "warmup": warmup,
        "fx_mean": fx_mean,
        "fy_mean": fy_mean,
        "fx_rms": fx_rms,
        "fy_rms": fy_rms,
        "n_samples": len(fx_history),
        "converged": converged,
    }

    return result


def main():
    # DOE matrix
    D_list = [16, 24, 32]
    KC_list = [0.5, 1.0, 2.0]
    beta_list = [20, 100]

    results = []
    for D in D_list:
        for KC in KC_list:
            for beta in beta_list:
                print(f"Running D={D}, KC={KC}, beta={beta} ...")
                try:
                    r = run_oscillating_cylinder(
                        D=D,
                        KC=KC,
                        beta=beta,
                        steps=2000,
                        warmup=500,
                        device="cpu",
                    )
                    results.append(r)
                except Exception as e:
                    print(f"  FAILED: {e}")
                    results.append({"D": D, "KC": KC, "beta": beta, "error": str(e)})

    # Save results to current directory (will be captured by cluster)
    output_file = "t2_root_cause.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
