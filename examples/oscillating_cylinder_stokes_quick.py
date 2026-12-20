#!/usr/bin/env python
"""Quick test: single case oscillating cylinder (very stable parameters)."""

import json
import math
import os
import sys
from pathlib import Path

import torch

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


def oscillating_wall_velocity(obstacle_mask, cx, cy, u_t):
    device = obstacle_mask.device
    ny, nx = obstacle_mask.shape
    ux_w = torch.full((ny, nx), u_t, device=device, dtype=torch.float32)
    uy_w = torch.zeros((ny, nx), device=device, dtype=torch.float32)
    return ux_w, uy_w


def moving_wall_bounce_back(f, mask, ux_w, uy_w):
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


def compute_force_momentum_exchange(f, obstacle, ux_w, uy_w):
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


def run_single_case(D, KC, beta, steps=500, warmup=100):
    dev = torch.device("cpu")

    # Use stable U_m calculation with lower tau target
    tau_target = 0.51  # Lower tau to reduce U_m
    nu = (tau_target - 0.5) / 3.0  # 0.00333
    Re_A = 4.0 * KC * beta**2
    U_m = nu * Re_A / D
    omega = U_m / (KC * D)
    tau = 3.0 * nu + 0.5

    print(f"  U_m={U_m:.4f}, Re_A={Re_A:.1f}, nu={nu:.6f}, tau={tau:.4f}")

    nx = int(10 * D)
    ny = int(4 * D)
    cx_obs, cy_obs = nx * 0.25, ny * 0.5
    radius = D / 2.0

    obstacle = cylinder_mask(nx, ny, cx_obs, cy_obs, radius, device=dev)
    wall_mask = make_channel_wall_mask(ny, nx, obstacle, device=dev)

    rho0 = torch.ones((ny, nx), device=dev)
    ux0 = torch.zeros((ny, nx), device=dev)
    uy0 = torch.zeros((ny, nx), device=dev)
    f = equilibrium(rho0, ux0, uy0, device=dev)
    f[:, obstacle] = 0.0

    fx_history = []
    fy_history = []
    converged = True

    for step in range(1, steps + 1):
        u_t = U_m * math.sin(omega * step)
        ux_w, uy_w = oscillating_wall_velocity(obstacle, cx_obs, cy_obs, u_t)
        f = collide_bgk(f, tau=tau)
        f = stream(f)
        f = moving_wall_bounce_back(f, obstacle, ux_w, uy_w)
        f = apply_simple_channel_boundaries(
            f, u_in=0.0, wall_mask=wall_mask, obstacle_mask=obstacle
        )

        if torch.isnan(f).any():
            print(f"  NaN detected at step {step}")
            converged = False
            break

        if step > warmup:
            fx, fy = compute_force_momentum_exchange(f, obstacle, ux_w, uy_w)
            fx_history.append(float(fx.item()))
            fy_history.append(float(fy.item()))

    fx_mean = sum(fx_history) / len(fx_history) if fx_history else 0.0
    fy_mean = sum(fy_history) / len(fy_history) if fy_history else 0.0

    return {
        "D": D,
        "KC": KC,
        "beta": beta,
        "Re_A": Re_A,
        "tau": tau,
        "fx_mean": fx_mean,
        "fy_mean": fy_mean,
        "n_samples": len(fx_history),
        "converged": converged,
    }


if __name__ == "__main__":
    # Run a few cases
    results = []
    for D in [16, 24, 32]:
        for KC in [0.5, 1.0, 2.0]:
            for beta in [20, 100]:
                print(f"Running D={D}, KC={KC}, beta={beta} ...")
                try:
                    r = run_single_case(D, KC, beta, steps=500, warmup=100)
                    results.append(r)
                except Exception as e:
                    print(f"  FAILED: {e}")
                    results.append({"D": D, "KC": KC, "beta": beta, "error": str(e)})

    # Save to output file
    # Keep user runs outside the tracked reference-audit evidence.  The
    # published mission receipt is preserved under the registered Benchmark.
    output_file = Path("t2_root_cause.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {output_file}")
