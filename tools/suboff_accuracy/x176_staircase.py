#!/usr/bin/env python3
"""X176: Container micro-benchmark for stair-case geometry error scaling (H5).

Runs SUBOFF at L=40/60/80 lattice units, ~200 steps each, computes C_T,
and fits C_T(L) ∝ L^(-p) to estimate the grid resolution needed for <2% error.

Usage:
    python3 tools/suboff_accuracy/x176_staircase.py [--output docs/suboff_accuracy/X176_results.json]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.solver3d import collide_bgk3d, stream3d
from tensorlbm.suboff_cad import SuboffConfig, build_suboff_mask


def compute_ct_momentum_deficit(f: torch.Tensor, domain_shape: tuple, 
                                hull_length: float, S_ref: float) -> float:
    """Compute C_T using momentum deficit in the wake region."""
    nz, ny, nx = domain_shape
    rho, ux, uy, uz = macroscopic3d(f)
    
    U_inf = 0.05
    # Wake region: downstream of hull
    wake_x0 = int(hull_length * 1.1)
    wake_x1 = nx - 2
    
    if wake_x1 <= wake_x0:
        return 0.0
    
    # Momentum deficit: sum rho * u * (u - U_inf) over wake
    deficit = 0.0
    count = 0
    for i in range(wake_x0, wake_x1):
        for j in range(2, ny - 2):
            for k in range(2, nz - 2):
                dx = rho[k, j, i] * ux[k, j, i] * (ux[k, j, i] - U_inf)
                deficit += abs(dx)
                count += 1
    
    if count == 0:
        return 0.0
    
    # Average deficit
    avg_deficit = deficit / count
    
    # C_T = 2 * F / (rho * U^2 * S)
    # F ≈ avg_deficit * U_inf (simplified)
    F = avg_deficit * U_inf
    C_T = 2.0 * F / (1.0 * (U_inf**2) * S_ref)
    
    return float(C_T)


def run_micro_case(nx: int, ny: int, nz: int, n_steps: int, tau: float, device: torch.device) -> dict:
    """Run a single micro-case."""
    config = SuboffConfig()
    center = (nx * 0.5, ny / 2.0, nz / 2.0)
    hull_length = nx * 0.8
    
    coarse_solid, _ = build_suboff_mask(
        "bare_hull",
        nx, ny, nz,
        cx=center[0], cy=center[1], cz=center[2],
        length=hull_length,
        config=config,
        device=device,
    )
    
    # Initialize
    rho = torch.ones((nz, ny, nx), device=device, dtype=torch.float32)
    ux = torch.full((nz, ny, nx), 0.05, device=device, dtype=torch.float32)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    f = equilibrium3d(rho, ux, uy, uz)
    
    t0 = time.time()
    ct_samples = []
    
    for step in range(n_steps):
        # Collision
        f = collide_bgk3d(f, tau)
        
        # Streaming
        f = stream3d(f)
        
        # Macroscopic
        rho, ux, uy, uz = macroscopic3d(f)
        
        # Boundary conditions
        # Inlet (x=0)
        ux[:, 0, :] = 0.05
        uy[:, 0, :] = 0.0
        uz[:, 0, :] = 0.0
        rho[:, 0, :] = 1.0
        
        # Outlet (x=Nx-1)
        ux[:, -1, :] = ux[:, -2, :]
        uy[:, -1, :] = uy[:, -2, :]
        uz[:, -1, :] = uz[:, -2, :]
        rho[:, -1, :] = rho[:, -2, :]
        
        # Top/Bottom/Sides
        ux[:, :, 0] = ux[:, :, 1]
        ux[:, :, -1] = ux[:, :, -2]
        uy[0, :, :] = uy[1, :, :]
        uy[-1, :, :] = uy[-2, :, :]
        uz[0, :, :] = uz[1, :, :]
        uz[-1, :, :] = uz[-2, :, :]
        
        # Compute C_T every 20 steps
        if step > 40 and step % 20 == 0:
            ct = compute_ct_momentum_deficit(f, (nx, ny, nz), hull_length, 5.0)
            ct_samples.append(ct)
    
    elapsed = time.time() - t0
    
    if len(ct_samples) > 0:
        ct_avg = sum(ct_samples) / len(ct_samples)
        ct_std = (sum((c - ct_avg)**2 for c in ct_samples) / max(len(ct_samples) - 1, 1)) ** 0.5
    else:
        ct_avg = 0.0
        ct_std = 0.0
    
    return {
        "nx": int(nx),
        "ny": int(ny),
        "nz": int(nz),
        "n_steps": int(n_steps),
        "tau": float(tau),
        "C_T_avg": float(ct_avg),
        "C_T_std": float(ct_std),
        "elapsed_s": float(elapsed),
        "diverged": not bool(torch.isfinite(f).all().item()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="docs/suboff_accuracy/X176_results.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    
    device = torch.device(args.device)
    tau = 0.6  # Lower tau for higher Re
    n_steps = 200
    
    cases = [
        {"nx": 40, "ny": 20, "nz": 20},
        {"nx": 60, "ny": 30, "nz": 30},
        {"nx": 80, "ny": 40, "nz": 40},
    ]
    
    results = []
    for case in cases:
        print(f"Running L={case['nx']}...")
        res = run_micro_case(case["nx"], case["ny"], case["nz"], n_steps, tau, device)
        results.append(res)
        print(f"  C_T={res['C_T_avg']:.2e} ± {res['C_T_std']:.2e}, elapsed={res['elapsed_s']:.1f}s")
    
    # Fit C_T vs 1/L
    L_vals = [r["nx"] for r in results]
    CT_vals = [r["C_T_avg"] for r in results]
    
    inv_L = [1.0 / L for L in L_vals]
    n = len(inv_L)
    sum_x = sum(inv_L)
    sum_y = sum(CT_vals)
    sum_xy = sum(x * y for x, y in zip(inv_L, CT_vals))
    sum_x2 = sum(x * x for x in inv_L)
    
    denom = n * sum_x2 - sum_x * sum_x
    if denom != 0:
        a = (n * sum_xy - sum_x * sum_y) / denom
        b = (sum_y - a * sum_x) / n
        y_mean = sum_y / n
        ss_tot = sum((y - y_mean)**2 for y in CT_vals)
        ss_res = sum((y - (a * x + b))**2 for x, y in zip(inv_L, CT_vals))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    else:
        a, b, r2 = 0.0, 0.0, 0.0
    
    if abs(b) > 1e-12:
        L_est_2pct = abs(a) / (0.02 * abs(b))
    else:
        L_est_2pct = float('inf')
    
    output = {
        "lane": "X176",
        "hypothesis": "H5: voxel stair-case error ∝ 1/L",
        "method": "container micro-benchmark L=40/60/80, 200 steps, BGK D3Q19, U=0.05, tau=0.6",
        "cases": results,
        "fit": {
            "model": "C_T = a * (1/L) + b",
            "a": float(a),
            "b": float(b),
            "R2": float(r2),
            "L_est_2pct": float(L_est_2pct) if not math.isinf(L_est_2pct) else None,
        },
        "note": "Container smoke test only; production validation requires far-end runs with ≥5 flow-throughs and stationarity checks.",
    }
    
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"Results written to {out_path}")
    return 0


if __name__ == "__main__":
    exit(main())
