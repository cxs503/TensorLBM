#!/usr/bin/env python3
"""
Benchmark: 3D diffuse-interface MDF sphere drag at Re=100.
Reference: Schiller-Naumann Cd = 1.0917 at Re=100.
Tolerance: 8% relative error on time-averaged Cd (last 20% of run).
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensorlbm.d3q19 import C, W, equilibrium3d, macroscopic3d
from tensorlbm.solver3d import collide_trt3d, stream3d_gather


def build_sphere_mask(nz, ny, nx, center, radius, xi):
    z = torch.arange(nz, dtype=torch.float64).view(nz, 1, 1)
    y = torch.arange(ny, dtype=torch.float64).view(1, ny, 1)
    x = torch.arange(nx, dtype=torch.float64).view(1, 1, nx)
    dist = torch.sqrt((z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2)
    phi = 0.5 * (1.0 - torch.tanh((dist - radius) / (xi / 2.0)))
    return phi


def run_benchmark(N=64, D=16, Re=100, xi=3, steps=8000, out_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64

    nz, ny, nx = N, N, N
    center = (N / 2, N / 2, N / 2)
    radius = D / 2.0

    U = 0.01
    nu = U * D / Re
    tau = 3.0 * nu + 0.5

    print(f"Grid: {N}x{N}x{N}, D={D}, Re={Re}, xi={xi}, steps={steps}")
    print(f"U={U}, nu={nu}, tau={tau}")

    phi = build_sphere_mask(nz, ny, nx, center, radius, xi).to(device, dtype)

    rho0 = torch.ones((nz, ny, nx), dtype=dtype, device=device)
    f = equilibrium3d(
        rho0, torch.zeros_like(rho0), torch.zeros_like(rho0), torch.zeros_like(rho0), device=device
    ).to(dtype)

    drag_history = []
    start_time = time.time()

    cs2 = 1.0 / 3.0
    c = C.to(device, dtype)
    w = W.to(device, dtype).view(19, 1, 1, 1)
    dt = 1.0

    # Stability: relax MDF force
    alpha = 0.5

    for step in range(steps):
        f = collide_trt3d(f, tau, lambda_trt=3.0 / 16.0)
        f = stream3d_gather(f)

        rho, ux, uy, uz = macroscopic3d(f)
        u_fluid = torch.stack([ux, uy, uz])
        u_target = torch.zeros_like(u_fluid)

        # Body force
        F_x = rho * U / (3.0 * tau)
        F_body = torch.stack([F_x, torch.zeros_like(F_x), torch.zeros_like(F_x)])
        cu_body = (
            c[:, 0].view(19, 1, 1, 1) * F_body[0]
            + c[:, 1].view(19, 1, 1, 1) * F_body[1]
            + c[:, 2].view(19, 1, 1, 1) * F_body[2]
        ) / cs2
        f += w * cu_body * dt

        # MDF force with relaxation
        F_mdf = alpha * phi.unsqueeze(0) * (u_target - u_fluid) / dt
        cu_mdf = (
            c[:, 0].view(19, 1, 1, 1) * F_mdf[0]
            + c[:, 1].view(19, 1, 1, 1) * F_mdf[1]
            + c[:, 2].view(19, 1, 1, 1) * F_mdf[2]
        ) / cs2
        f += w * cu_mdf * dt

        # Check stability
        if torch.isnan(f).any():
            print(f"NaN detected at step {step}")
            break

        rho_new, ux_new, uy_new, uz_new = macroscopic3d(f)
        u_new = torch.stack([ux_new, uy_new, uz_new])
        dM = phi.unsqueeze(0) * rho_new * (u_new - u_fluid) / dt
        Fx_drag = dM[0].sum().item()

        drag_history.append(Fx_drag)

        if step % 1000 == 0:
            print(f"Step {step:5d} | Fx_drag={Fx_drag:.6f} | time={time.time() - start_time:.1f}s")

    if not drag_history:
        print("No data collected.")
        return None

    n_avg = int(steps * 0.2)
    drag_avg = sum(drag_history[-n_avg:]) / n_avg

    rho_fluid = 1.0
    A = 3.141592653589793 * (D / 2.0) ** 2
    Cd = drag_avg / (0.5 * rho_fluid * U**2 * A)

    Cd_ref = 24.0 / Re * (1.0 + 0.15 * Re**0.687)
    error_pct = abs(Cd - Cd_ref) / Cd_ref * 100.0
    passed = error_pct <= 8.0

    result = {
        "case": "LBM-IB3D-MDF-SPHERE-RE100",
        "params": {
            "Re": Re,
            "xi": xi,
            "grid": [N, N, N],
            "D": D,
            "steps": steps,
            "tau": tau,
            "nu": nu,
            "U": U,
        },
        "results": {
            "Cd_mean": Cd,
            "Cd_ref": Cd_ref,
            "error_pct": error_pct,
            "drag_avg": drag_avg,
            "passed": passed,
        },
        "history_length": len(drag_history),
    }

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {out_path}")

    print(
        f"Cd={Cd:.4f}, Cd_ref={Cd_ref:.4f}, error={error_pct:.2f}%, {'PASS' if passed else 'FAIL'}"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=64)
    parser.add_argument("--D", type=int, default=16)
    parser.add_argument("--Re", type=int, default=100)
    parser.add_argument("--xi", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--out", type=str, default="runs/ib3d_mdf_sphere_re100.json")
    args = parser.parse_args()
    run_benchmark(args.N, args.D, args.Re, args.xi, args.steps, args.out)
