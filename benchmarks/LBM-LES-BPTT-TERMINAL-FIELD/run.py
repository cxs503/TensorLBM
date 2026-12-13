#!/usr/bin/env python3
"""Benchmark runner for LBM-LES-BPTT-TERMINAL-FIELD.

Runs the TGV anchor with BPTT calibration of the Smagorinsky constant
against a filtered 128^2 reference, and evaluates the terminal field error.
"""

import sys
import json
import os
import argparse
import torch
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorlbm.les_graph_unroll.tgv_anchor import run_tgv_anchor, AnchorConfig

def main():
    parser = argparse.ArgumentParser(description="LBM-LES-BPTT-TERMINAL-FIELD Benchmark")
    parser.add_argument("--nx_c", type=int, default=32, help="Coarse grid size")
    parser.add_argument("--nx_r", type=int, default=128, help="Reference grid size")
    parser.add_argument("--Re", type=float, default=500.0, help="Reynolds number")
    parser.add_argument("--U0", type=float, default=0.1, help="Reference velocity")
    parser.add_argument("--T", type=int, default=200, help="Total steps")
    parser.add_argument("--out", type=str, default="runs/les_bptt_terminal.json", help="Output path")
    args = parser.parse_args()
    
    # Benchmark parameters
    cfg = AnchorConfig(
        u0=args.U0,
        re=args.Re,
        nx_les=args.nx_c,
        nx_ref=args.nx_r,
        n_steps=args.T,
        train_steps=(50, 100, 150),
        holdout_step=args.T,
        closure="smagorinsky",
        objective="field",
        theta_init=0.02,
        iters=20,
        lr=0.1,
        sweep=tuple(round(0.025 * i, 4) for i in range(25))
    )
    
    # Run the anchor
    report = run_tgv_anchor(cfg)
    
    # Extract the terminal field error
    holdout = report["holdout"]["selected"]
    field_err = holdout["field_err"]
    
    # Threshold
    threshold = 0.15
    
    # Verdict
    verdict = "PASS" if field_err < threshold else "FAIL"
    
    # Save report
    out_dir = os.path.dirname(os.path.abspath(__file__))
    runs_dir = os.path.join(out_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    
    report_path = os.path.join(runs_dir, "report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
        
    # Save verdict
    verdict_data = {
        "mission_id": "M32059",
        "round": 1,
        "verdict": verdict,
        "quantity": "terminal_relative_L2_velocity_field_error",
        "ref": {
            "value": threshold,
            "unit": "threshold (fraction)",
            "source": "owner 15% precision standard"
        },
        "got": {
            "value": field_err,
            "unit": "fraction"
        },
        "rel_error": {
            "value": field_err, # The error itself is the metric
            "unit": "fraction"
        },
        "tolerance": {
            "rel_tol": threshold,
            "quantity": "terminal_relative_L2_velocity_field_error"
        },
        "repro_cmd": f"PYTHONPATH=src python3 benchmarks/LBM-LES-BPTT-TERMINAL-FIELD/run.py --nx_c {args.nx_c} --nx_r {args.nx_r} --Re {args.Re} --U0 {args.U0} --T {args.T} --out {args.out}",
        "artifacts": [report_path],
        "notes": f"BPTT selected theta={holdout['theta']:.4f}. Field error {field_err:.4f} vs threshold {threshold}. {'PASS' if verdict == 'PASS' else 'FAIL'}."
    }
    
    verdict_path = os.path.join(out_dir, "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump(verdict_data, f, indent=2)
        
    print(f"Verdict: {verdict}")
    print(f"Field Error: {field_err}")
    print(f"Report saved to {report_path}")
    print(f"Verdict saved to {verdict_path}")

if __name__ == "__main__":
    main()
