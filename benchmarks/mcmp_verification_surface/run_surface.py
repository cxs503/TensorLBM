"""Runner for the MCMP verification surface (gap GAP-LBM-MCMP, p9148).

Runs all five pre-registered gates and writes the machine-readable verdict to
``runs/mcmp_verification_surface/verdict.json`` (plus per-gate detail files).

Usage:
    PYTHONPATH=src python benchmarks/mcmp_verification_surface/run_surface.py
    PYTHONPATH=src python benchmarks/mcmp_verification_surface/run_surface.py --quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.mcmp_verification_surface import (
    J1_TOL,
    J2_TOL,
    J3_TOL,
    J4_TOL,
    run_verification_surface,
)

# This box has 128 cores and is shared: pin to a single thread for the small
# tensors of these runs (measured 57 ms/step with 8 threads vs 3.8 ms/step with one).
torch.set_num_threads(1)


def main() -> None:
    p = argparse.ArgumentParser(description="MCMP verification surface runner")
    p.add_argument("--quick", action="store_true", help="reduced protocol (smoke)")
    p.add_argument("--out", default=str(REPO_ROOT / "runs" / "mcmp_verification_surface"))
    p.add_argument("--G12", type=float, default=-2.5)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--radii", type=float, nargs="+", default=[12.0, 16.0, 20.0])
    p.add_argument("--bubble-radii", type=float, nargs="+", default=[28.0])
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--bubble-steps", type=int, default=4000)
    p.add_argument("--rt-lam", type=int, default=64)
    p.add_argument("--rt-steps", type=int, default=2500)
    args = p.parse_args()

    if args.quick:
        args.n = 64
        args.radii = [10.0, 14.0]
        args.bubble_radii = [20.0]
        args.steps = 2000
        args.bubble_steps = 1500
        args.rt_steps = 1500

    t0 = time.time()
    verdict = run_verification_surface(
        out_dir=args.out,
        G_12=args.G12,
        n=args.n,
        radii=list(args.radii),
        bubble_radii=list(args.bubble_radii),
        steps=args.steps,
        bubble_steps=args.bubble_steps,
        rt_lam=args.rt_lam,
        rt_steps=args.rt_steps,
    )
    elapsed = time.time() - t0

    print(f"\nMCMP verification surface — {elapsed:.1f}s")
    for gate, v in verdict["gates"].items():
        print(f"  {gate}: value={v['value']:.4f} tol={v['tol']} pass={v['pass']}")
    print(f"  n_all_pass = {verdict['n_all_pass']} / {verdict['n_gates']}")
    print(f"  verdict -> {args.out}/verdict.json")


if __name__ == "__main__":
    main()
