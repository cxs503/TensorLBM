#!/usr/bin/env python3
"""
Benchmark runner for LBM-DHC-RA1E5-UMAX.
Computes de Vahl Davis square cavity natural convection at Ra=1e5, Pr=0.71.
Extracts max horizontal velocity on vertical center-line, diffusion-scaled.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

# Ensure src is in path
# The benchmark is in benchmarks/LBM-DHC-RA1E5-UMAX/
# The repo root is two levels up: benchmarks/ -> repo/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "repo", "src"))

from tensorlbm.conjugate_thermal.cases import cavity_natural_convection


def run_benchmark(N, nsteps, out_path):
    print(f"Starting benchmark: N={N}, steps={nsteps}")
    start_time = time.time()

    # Run the simulation
    # Note: cavity_natural_convection uses DDF2D with D2Q9/D2Q5
    result = cavity_natural_convection(
        ra=1.0e5,
        pr=0.71,
        n=N,
        nu=0.02,
        nsteps=nsteps,
        tol=1e-6,
        check_every=500,
        dtype=torch.float64,
    )

    elapsed = time.time() - start_time
    print(f"Simulation completed in {elapsed:.2f}s")

    # Extract fields
    ux = result["fields"]["ux"]  # shape (N, N)
    H = result["H"]  # H = N - 2
    alpha = result["alpha"]

    # Compute max |u_x| on vertical center-line
    # Center line index
    center_idx = N // 2
    ux_center = ux[:, center_idx]
    u_max_lat = np.max(np.abs(ux_center))

    # Scale to diffusion units: u*H/alpha
    u_max_diff = u_max_lat * H / alpha

    print(f"Max |u_x| on center-line (lattice): {u_max_lat:.6f}")
    print(f"Max |u_x| on center-line (diffusion-scaled): {u_max_diff:.6f}")

    # Reference value
    ref_value = 34.72

    # Calculate relative error
    rel_error = abs(u_max_diff - ref_value) / ref_value

    print(f"Reference value: {ref_value}")
    print(f"Relative error: {rel_error:.6f}")

    # Prepare output
    output = {
        "case": "LBM-DHC-RA1E5-UMAX",
        "N": N,
        "nsteps": nsteps,
        "u_max_lattice": float(u_max_lat),
        "u_max_diffusion_scaled": float(u_max_diff),
        "ref_value": ref_value,
        "rel_error": float(rel_error),
        "tolerance": 0.08,
        "verdict": "PASS" if rel_error <= 0.08 else "FAIL",
        "elapsed_seconds": elapsed,
        "converged": result.get("converged", False),
        "nu_mean": result.get("nu_mean", None),
    }

    # Save results
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {out_path}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LBM-DHC-RA1E5-UMAX benchmark")
    parser.add_argument("--N", type=int, default=64, help="Grid size")
    parser.add_argument("--steps", type=int, default=300000, help="Number of steps")
    parser.add_argument(
        "--out", type=str, default="runs/dhc_ra1e5_umax.json", help="Output file path"
    )
    args = parser.parse_args()

    run_benchmark(args.N, args.steps, args.out)
