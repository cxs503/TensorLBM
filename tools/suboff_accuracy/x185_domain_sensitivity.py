#!/usr/bin/env python3
"""X185: H4 domain-size sensitivity micro-run for SUBOFF.

Runs the SUBOFF fast CPU solver with different domain multipliers
(4L, 6L, 8L, 12L in x; 2.1L fixed in y/z) to quantify the effect
of domain size on C_T at Re=1000.

C_T = fx / (0.5 * rho0 * u_in^2 * S_lu2)
where S_lu2 is the analytic bare-hull wetted area in lattice units.

Usage:
    python3 x185_domain_sensitivity.py --output results.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast, SuboffGrid


def analytic_wetted_area_lu2(L: float) -> float:
    """Analytic bare-hull wetted area in lattice units.
    
    Based on the SUBOFF geometry: S = 5.991554684 m^2 at L=4.356 m.
    In lattice units: S_lu2 = 0.315764851 * L^2.
    """
    return 0.315764851 * L * L


def run_case_with_domain(L: float, domain_x_mult: float, re: float = 1000.0,
                         u_in: float = 0.06, steps: int = 500, warm: int = 100) -> dict:
    """Run a single case with a custom domain x-multiplier.
    
    We patch SuboffGrid.big temporarily for the entire run.
    """
    # Save original method
    orig_big = SuboffGrid.big
    
    # Create a closure that captures domain_x_mult
    def patched_big(length):
        nx = int(round(domain_x_mult * length))
        ny = nz = int(round(2.1 * length))
        return SuboffGrid(L=length, nz=ny, ny=ny, nx=nx, cx=2.0 * length,
                          cy=ny / 2.0, cz=ny / 2.0)
    
    # Replace the classmethod
    SuboffGrid.big = classmethod(lambda cls, length: patched_big(length))
    
    try:
        cfg = SuboffFastConfig(L=L, steps=steps, re=re, u_in=u_in, warm=warm,
                               P=1, threads=0, max_wall=300.0, tag=f"dom{domain_x_mult}L")
        
        # Calculate C_T from the result
        start = time.time()
        result = run_suboff_fast(cfg)
        elapsed = time.time() - start
        
        if "error" in result:
            return {"error": result["error"], "elapsed_s": elapsed}
        
        # Extract force from the result
        fx_mean = result.get("fx_mean_tail", None)
        
        if fx_mean is None:
            return {"error": "No fx_mean_tail in result", "elapsed_s": elapsed}
        
        # Calculate C_T
        S_lu2 = analytic_wetted_area_lu2(L)
        rho0 = cfg.rho0
        u_in = cfg.u_in
        ct = fx_mean / (0.5 * rho0 * u_in**2 * S_lu2)
        
        return {
            "L": L,
            "domain_x_mult": domain_x_mult,
            "re": re,
            "steps": steps,
            "elapsed_s": elapsed,
            "fx_mean": fx_mean,
            "Ct_cv": ct,
            "S_lu2": S_lu2,
            "steps_completed": result.get("steps", steps),
        }
    finally:
        # Restore original method
        SuboffGrid.big = orig_big


def main():
    import argparse
    parser = argparse.ArgumentParser(description="X185 Domain Sensitivity")
    parser.add_argument("--output", type=str, default="x185_results.json",
                        help="Output JSON file")
    parser.add_argument("--L", type=float, default=20.0, help="Hull length")
    parser.add_argument("--Re", type=float, default=1000.0, help="Reynolds number")
    parser.add_argument("--domain-multipliers", nargs="+", type=float,
                        default=[4.0, 6.0, 8.0, 12.0],
                        help="Domain x-multipliers (e.g., 4 6 8 12)")
    args = parser.parse_args()
    
    results = []
    ct_ref = 0.003142  # AFF-1 experimental reference
    
    for dom_mult in args.domain_multipliers:
        print(f"\n{'='*60}")
        print(f"Running: L={args.L}, Re={args.Re}, domain={dom_mult}L x 2.1L x 2.1L")
        print(f"{'='*60}")
        
        result = run_case_with_domain(L=args.L, domain_x_mult=dom_mult, re=args.Re,
                                      steps=500, warm=100)
        
        if "error" in result:
            print(f"ERROR: {result['error']}")
            results.append(result)
            continue
        
        # Calculate relative error vs reference
        if result["Ct_cv"] is not None:
            result["rel_err_pct"] = abs(result["Ct_cv"] - ct_ref) / ct_ref * 100.0
        else:
            result["rel_err_pct"] = None
        
        print(f"C_T_cv = {result['Ct_cv']:.6f}")
        print(f"fx_mean = {result['fx_mean']:.6f}")
        print(f"Elapsed = {result['elapsed_s']:.1f}s")
        if result["rel_err_pct"] is not None:
            print(f"Rel err vs AFF-1 = {result['rel_err_pct']:.2f}%")
        
        results.append(result)
    
    # Compute deltas between domain sizes
    if len(results) >= 2:
        ct_6l = next((r["Ct_cv"] for r in results if r["domain_x_mult"] == 6.0), None)
        ct_4l = next((r["Ct_cv"] for r in results if r["domain_x_mult"] == 4.0), None)
        ct_8l = next((r["Ct_cv"] for r in results if r["domain_x_mult"] == 8.0), None)
        ct_12l = next((r["Ct_cv"] for r in results if r["domain_x_mult"] == 12.0), None)
        
        deltas = {}
        if ct_4l and ct_6l:
            deltas["delta_4L_6L"] = abs(ct_4l - ct_6l) / abs(ct_6l) * 100.0 if ct_6l != 0 else None
        if ct_6l and ct_8l:
            deltas["delta_6L_8L"] = abs(ct_6l - ct_8l) / abs(ct_6l) * 100.0 if ct_6l != 0 else None
        if ct_8l and ct_12l:
            deltas["delta_8L_12L"] = abs(ct_8l - ct_12l) / abs(ct_8l) * 100.0 if ct_8l != 0 else None
        
        results.append({"_deltas": deltas})
    
    # Write output
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Results written to {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
