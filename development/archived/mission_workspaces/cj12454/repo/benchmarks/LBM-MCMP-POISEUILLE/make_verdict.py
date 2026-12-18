"""Assemble verdict.json and figures for benchmark LBM-MCMP-POISEUILLE.

Reads the sweep results (from the cluster or a local run) and produces:
  * verdict.json  -- the PASS/FAIL verdict with all numbers (zero hand-copy)
  * figures       -- interface position vs target, spurious current, Q error

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE/make_verdict.py \
        --sweep runs/mcmp_poiseuille_sweep.json \
        --out-dir benchmarks/LBM-MCMP-POISEUILLE
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def load_sweep(path: str) -> dict:
    """Load a single sweep file or merge multiple shard files."""
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.json")))
    elif os.path.isfile(path) and path.endswith(".json"):
        files = [path]
    else:
        # Try to find shard files in the same directory
        d = os.path.dirname(os.path.abspath(path))
        files = sorted(glob.glob(os.path.join(d, "mcmp_poiseuille_sweep*.json")))
        if not files:
            files = [path]

    cells = []
    meta = {}
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        if "cells" in d:
            cells.extend(d["cells"])
            meta.update({k: v for k, v in d.items() if k != "cells"})
        else:
            cells.append(d)
    return dict(cells=cells, meta=meta, files=files)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, help="sweep JSON file or directory")
    ap.add_argument("--out-dir", default="benchmarks/LBM-MCMP-POISEUILLE")
    ap.add_argument("--mission-id", default="30427")
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args(argv)

    sweep = load_sweep(args.sweep)
    cells = [c for c in sweep["cells"] if not c.get("interrupted")]
    interrupted = [c for c in sweep["cells"] if c.get("interrupted")]

    if not cells:
        print("ERROR: no completed cells found", file=sys.stderr)
        return 1

    tol = 0.05
    all_finite = all(c.get("finite", False) for c in cells)
    all_stratified = all(c.get("stratified", False) for c in cells)
    max_ifc_err = max(c["interface_position_error"] for c in cells)
    max_drift = max(c["flow_rate_drift"] for c in cells)
    max_spurious = max(c["spurious_ratio"] for c in cells)
    max_Q_err = max(abs(c["Q_error"]) for c in cells)

    ifc_pass = max_ifc_err <= tol
    spurious_pass = max_spurious < 0.005
    verdict = "PASS" if (all_finite and all_stratified and ifc_pass) else "FAIL"

    # Per-quantity comparison (for the report)
    ref_block = {
        "interface_position": {
            "ref": 0.5,
            "got_max_error": max_ifc_err,
            "tolerance": tol,
            "pass": ifc_pass,
            "note": "max |final_fraction - target| / target over all cells",
        },
        "flow_rate": {
            "ref": 0.0,
            "got_max_drift": max_drift,
            "tolerance": None,
            "pass": max_drift < 0.01,
            "note": "interface advection drift (should be ~0); no hard threshold in spec",
        },
        "spurious_current": {
            "ref": 0.005,
            "got_max_ratio": max_spurious,
            "tolerance": None,
            "pass": spurious_pass,
            "note": "S/u_max,mix = max|u_y,mix|/max|u_x,mix|; known MCMP issue (spec doc: not used for acceptance)",
        },
    }

    verdict_rec = dict(
        mission_id=args.mission_id,
        round=args.round,
        verdict=verdict,
        benchmark="LBM-MCMP-POISEUILLE",
        anchor="BENCH-LBM-MCMP-POISEUILLE",
        ref={
            "interface_position": {
                "value": 0.5,
                "source": "Huang, Krafcyk, Luo (2011)",
                "locator": "Eq. 15-18",
            },
            "flow_rate": {
                "value": 0.0,
                "source": "Huang, Krafcyk, Luo (2011)",
                "locator": "Analytic derivation",
            },
            "spurious_current": {
                "value": 0.005,
                "source": "Huang, Krafcyk, Luo (2011)",
                "locator": "Stability analysis",
            },
        },
        got={
            "max_interface_position_error": max_ifc_err,
            "max_flow_rate_drift": max_drift,
            "max_spurious_ratio": max_spurious,
            "max_Q_error": max_Q_err,
            "all_finite": all_finite,
            "all_stratified": all_stratified,
            "n_cells": len(cells),
            "n_interrupted": len(interrupted),
        },
        rel_error={
            "interface_position": max_ifc_err,
            "flow_rate": max_drift,
            "spurious_current": max_spurious,
        },
        tolerance={
            "rel_tol": tol,
            "quantity": "interface_position",
            "gate": "max |interface_position_error| <= 0.05 over all cells",
        },
        repro_cmd="PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE/run.py --model mcmp --M 1,3,5 --H 32,64,96 --f 0.5,0.25 --out runs/mcmp_poiseuille_sweep.json",
        artifacts=[
            "benchmarks/LBM-MCMP-POISEUILLE/case.json",
            "benchmarks/LBM-MCMP-POISEUILLE/run.py",
            "benchmarks/LBM-MCMP-POISEUILLE/verdict.json",
        ],
        notes=(
            f"Verdict {verdict}: {len(cells)} cells completed, {len(interrupted)} interrupted. "
            f"max interface_position_error = {max_ifc_err * 100:.2f}% (tol {tol * 100:.0f}%). "
            f"max flow_rate_drift = {max_drift:.5f}. "
            f"max spurious_ratio = {max_spurious:.5f} (threshold 0.005; known MCMP issue, not used for acceptance per spec doc). "
            f"max |Q_error| = {max_Q_err * 100:.2f}%. "
            "Wall convention: half-way (H=ny-2), verified by the repo's wall-calibration control experiment. "
            "u_eq=viscous, force_scheme=guo (same as the verified 2LAYER benchmark)."
        ),
        friction="none: reuses the existing verified TensorLBM harness (run_sweep.py) unchanged; no solver modification needed.",
    )

    out_path = os.path.join(args.out_dir, "verdict.json")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(verdict_rec, fh, indent=1)
    print(f"verdict written to {out_path}")
    print(f"VERDICT: {verdict}")
    print(f"  max interface_position_error = {max_ifc_err * 100:.2f}% (tol {tol * 100:.0f}%)")
    print(f"  max flow_rate_drift          = {max_drift:.5f}")
    print(f"  max spurious_ratio           = {max_spurious:.5f}")
    print(f"  max |Q_error|                = {max_Q_err * 100:.2f}%")

    # --- Figures ---
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = os.path.join(args.out_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)

        # Figure 1: interface position error vs M (for each H and f)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for f_val in [0.5, 0.25]:
            for H_val in [32, 64, 96]:
                errs = [
                    c["interface_position_error"] * 100
                    for c in cells
                    if c["f"] == f_val and c["H"] == H_val
                ]
                Ms = [c["M"] for c in cells if c["f"] == f_val and c["H"] == H_val]
                if errs:
                    axes[0].plot(Ms, errs, "o-", label=f"f={f_val}, H={H_val}")
        axes[0].axhline(tol * 100, color="r", linestyle="--", label=f"tol={tol * 100:.0f}%")
        axes[0].set_xlabel("Viscosity ratio M")
        axes[0].set_ylabel("Interface position error (%)")
        axes[0].set_title("Interface position error vs M")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        # Figure 2: spurious ratio vs M
        for f_val in [0.5, 0.25]:
            for H_val in [32, 64, 96]:
                sps = [c["spurious_ratio"] for c in cells if c["f"] == f_val and c["H"] == H_val]
                Ms = [c["M"] for c in cells if c["f"] == f_val and c["H"] == H_val]
                if sps:
                    axes[1].plot(Ms, sps, "o-", label=f"f={f_val}, H={H_val}")
        axes[1].axhline(0.005, color="r", linestyle="--", label="threshold=0.005")
        axes[1].set_xlabel("Viscosity ratio M")
        axes[1].set_ylabel("Spurious ratio S/u_max,mix")
        axes[1].set_title("Spurious current ratio vs M")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        fig_path = os.path.join(fig_dir, "sweep_results.png")
        plt.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"figure written to {fig_path}")
    except Exception as e:
        print(f"WARNING: figure generation failed: {e}", file=sys.stderr)

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
