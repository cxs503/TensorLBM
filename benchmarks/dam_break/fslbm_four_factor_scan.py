#!/usr/bin/env python3
"""Four-factor scan for Körner free-surface LBM dam-break.

Factors:
1. Vertical resolution (h0): 8, 12, 16, 24, 32
2. Mach number (via tau): 0.52, 0.55, 0.6
3. Interface thickness (cell_conversion_threshold): 0.01, 0.05, 0.1
4. Reconstruction scheme: 'single' (default), 'multi' (experimental)

Goal: Fit scaling law for p95/Δy and identify budget for roller-scale breaking.
"""

# ruff: noqa: I001

from __future__ import annotations

import argparse
import json
import os  # noqa: F401
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parents[2] / "src"))

from benchmarks.dam_break.fslbm_driver import FSConfig, run as run_fs
from benchmarks.dam_break import common


def compute_p95_error(profiles, t_star_end, h0, g, a):
    """Compute p95 error of the depth profile vs. Ritter anchor."""
    depth = np.asarray(profiles[f"{t_star_end:.3f}"]["depth_x"])
    x = np.arange(len(depth)) + 0.5
    metrics = common.profile_metrics(x, depth, t_star_end * h0 / 0.08, h0, g, a)
    return metrics["rel_l1"]


def run_single_case(h0, tau, threshold, recon, t_star_end=0.8):
    """Run a single case."""
    config = FSConfig(
        h0=h0,
        tau=tau,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        reynolds_target=None,
        cell_conversion_threshold=threshold,
        reconstruction=recon,
    )

    print(f"Running: h0={h0}, tau={tau}, thresh={threshold}, recon={recon}")
    t0 = time.time()
    result = run_fs(config, checkpoints=(t_star_end,))
    elapsed = time.time() - t0

    # Compute metrics
    p95_err = compute_p95_error(result["profiles"], t_star_end, h0, config.g, h0)
    mass_drift = result["mass_drift_max_abs"]

    return {
        "h0": h0,
        "tau": tau,
        "threshold": threshold,
        "reconstruction": recon,
        "p95_error": p95_err,
        "mass_drift": mass_drift,
        "elapsed_s": elapsed,
        "grid": result["grid"],
        "nan_step": result["nan_step"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="fslbm_scan_results.json")
    parser.add_argument("--h0", nargs="+", type=int, default=[8, 12, 16, 24, 32])
    parser.add_argument("--tau", nargs="+", type=float, default=[0.52, 0.55, 0.6])
    parser.add_argument("--threshold", nargs="+", type=float, default=[0.01, 0.05, 0.1])
    parser.add_argument("--recon", nargs="+", default=["single", "multi"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()

    # Generate all combinations
    import itertools

    combinations = list(itertools.product(args.h0, args.tau, args.threshold, args.recon))

    # Shard the combinations
    shard_size = len(combinations) // args.shards
    start = args.shard * shard_size
    end = start + shard_size if args.shard < args.shards - 1 else len(combinations)
    shard_combinations = combinations[start:end]

    print(f"Running shard {args.shard}/{args.shards}: {len(shard_combinations)} cases")

    results = []
    for i, (h0, tau, threshold, recon) in enumerate(shard_combinations):
        try:
            result = run_single_case(h0, tau, threshold, recon)
            results.append(result)
        except Exception as e:
            print(f"  Error: {e}")
            results.append(
                {
                    "h0": h0,
                    "tau": tau,
                    "threshold": threshold,
                    "reconstruction": recon,
                    "error": str(e),
                }
            )
        print(f"  [{i + 1}/{len(shard_combinations)}] Done")

    # Save results
    out_path = Path(args.out)
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        existing.extend(results)
        results = existing

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
