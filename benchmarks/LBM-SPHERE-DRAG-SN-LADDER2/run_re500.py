#!/usr/bin/env python3
"""LADDER2 Re=500 runner — BFL arm at a CPU-feasible resolution.

The spec Re=500 arm (case.json params.Re_arms["500"]) is D=40, 8D x 7D x 7D
(320x280x280 = 25M cells), 12000 steps — ~26 h on the loong64 CPU cluster,
infeasible in a single 2 h-cap job.  This runner executes the SAME BFL BGK
solver chain (tensorlbm.bfl_common + collide_bgk3d + Bouzidi interpolated
wall) at a reduced resolution (--D, default 24) with the same Re=500 physics
(tau = 0.5 + 3*nu, nu = u_lb*D/Re), and reports the effective Re, Mach number,
blockage and the Cd window-mean.  The resolution reduction is a documented
deviation (see verdict notes); the physics (Re=500, S-N reference 0.562665)
is unchanged.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-LADDER2/run_re500.py \
        --D 24 --steps 5000 --threads 128 --out runs/sphere_ladder2_re500.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from run import run_bfl_arm  # noqa: E402  (same package)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--D", type=int, default=24)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default="runs/sphere_ladder2_re500.json")
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--window_frac", type=float, default=0.2)
    args = ap.parse_args()

    # Re=500: tau = 0.5 + 3*nu, nu = u_lb*D/Re = 0.05*D/500
    D = args.D
    u_lb = 0.05
    nu = u_lb * D / 500.0
    tau = 0.5 + 3.0 * nu

    rec = run_bfl_arm(
        args.out,
        re=500,
        d=D,
        steps=args.steps,
        tau=tau,
        u_lb=u_lb,
        up=3.0,
        down=4.0,
        lat=3.0,
        sample=args.sample,
        window_frac=args.window_frac,
        tol=0.08,
        threads=args.threads,
        device=args.device,
        collision="bgk",
        force_method="wet_mem",
    )
    # Tag the resolution deviation for the verdict.
    rec["spec_D"] = 40
    rec["spec_steps"] = 12000
    rec["resolution_deviation"] = f"D={D} (spec 40), steps={args.steps} (spec 12000)"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"Re=500 result -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
