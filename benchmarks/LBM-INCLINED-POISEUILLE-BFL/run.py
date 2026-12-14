#!/usr/bin/env python3
"""Benchmark: LBM-INCLINED-POISEUILLE-BFL (Stable via tensorlbm)"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from tensorlbm.aa_fused_push_pull import equilibrium, fused_push_pull_step, macroscopic


def make_inclined_mask(nx, ny, m, H):
    norm = math.sqrt(1 + m**2)
    nx_n, ny_n = -m / norm, 1.0 / norm
    y, x = np.mgrid[0:ny, 0:nx]
    s = nx_n * x + ny_n * y
    return ~((s >= 0) & (s <= H))


def run_benchmark(nx, ny, slope, H_list, tau, G, steps, arms, out_path):
    results = {}
    nu = (tau - 0.5) / 3.0
    m = slope
    norm = math.sqrt(1 + m**2)
    tangent_x, tangent_y = 1.0 / norm, m / norm
    fx, fy = 6.0 * G * tangent_x, 6.0 * G * tangent_y
    force = torch.tensor([fx, fy], dtype=torch.float64)

    for H in H_list:
        for arm in arms:
            print(f"Running H={H}, arm={arm}...")
            solid = torch.tensor(make_inclined_mask(nx, ny, m, H), dtype=torch.bool)
            f = equilibrium(
                torch.ones((ny, nx), dtype=torch.float64),
                torch.zeros((ny, nx), dtype=torch.float64),
                torch.zeros((ny, nx), dtype=torch.float64),
            )
            u_max_history = []
            for step in range(steps):
                f = fused_push_pull_step(f, tau, solid=solid, force=force)
                rho, ux, uy = macroscopic(f, force)
                u_t = ux * tangent_x + uy * tangent_y
                u_max_history.append(u_t.max().item())
            u_t_np = u_t.cpu().numpy()
            u_max = float(u_t_np.max())
            y, x = np.mgrid[0:ny, 0:nx]
            s = -m / norm * x + 1.0 / norm * y
            u_exact = G * s * (H - s) / (2.0 * nu)
            u_exact_max = float(u_exact.max())
            u_profile_ratio = u_max / u_exact_max if u_exact_max > 0 else 0
            error = float(np.max(np.abs(u_t_np - u_exact)) / u_max if u_max > 0 else 0)
            if len(u_max_history) > 1:
                stationarity_rel = float(
                    (np.max(u_max_history) - np.min(u_max_history)) / np.mean(u_max_history)
                )
            else:
                stationarity_rel = 0.0
            key = f"H{H}_{arm}"
            results[key] = {
                "H": H,
                "arm": arm,
                "u_max": u_max,
                "u_exact_max": u_exact_max,
                "u_profile_ratio": u_profile_ratio,
                "error": error,
                "stationarity_rel": stationarity_rel,
                "steps": steps,
            }
            print(f"  u_max={u_max:.6e}, ratio={u_profile_ratio:.4f}, stat={stationarity_rel:.2e}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=192)
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--slope", type=float, default=0.3333333333)
    parser.add_argument("--H", type=str, default="24,48")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--G", type=float, default=1e-5)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--arm", type=str, default="staircase")
    parser.add_argument("--out", type=str, default="runs/LBM-INCLINED-POISEUILLE-BFL/results.json")
    args = parser.parse_args()
    H_list = [int(h) for h in args.H.split(",")]
    arms = [a.strip() for a in args.arm.split(",")]
    results = run_benchmark(
        args.nx, args.ny, args.slope, H_list, args.tau, args.G, args.steps, arms, args.out
    )
    print("\n" + "=" * 60 + "\nBENCHMARK SUMMARY\n" + "=" * 60)
    for k, v in results.items():
        print(f"\n{k}:")
        for kk, vv in v.items():
            print(f"  {kk}: {vv}")


if __name__ == "__main__":
    main()
