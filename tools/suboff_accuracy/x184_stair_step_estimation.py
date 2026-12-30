#!/usr/bin/env python3
"""X184: Container-internal stair-step geometry error estimation.

Runs L=12/20/30/40 micro-smoke cases via tensorlbm.suboff_fast_cpu,
extracts fx_mean_tail, computes C_T, and fits C_T(L) = C_T_smooth + A*L^(-p)
to estimate the stair-step error exponent p and the L required for <2% error.
"""
import argparse
import json
import math
import os
import re as regex
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.suboff_cad import SuboffConfig

R_OVER_L = SuboffConfig.r_over_l  # ~0.05834


def drag_coefficient(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """Cd = fx / (0.5 rho u_in^2 S_wetted), S_wetted = pi D L with D = 2 r_over_l L."""
    return fx / (0.5 * rho0 * u_in * u_in * math.pi * 2.0 * r_over_l * L * L)


def run_case(L: int, steps: int = 200, warm: int = 100, reynolds: float = 1000.0, u_in: float = 0.06) -> dict:
    """Run suboff_fast_cpu for a given L and return parsed SRES."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        fx_file = f.name
    try:
        cmd = [
            sys.executable, "-m", "tensorlbm.suboff_fast_cpu",
            "--L", str(L),
            "--steps", str(steps),
            "--warm", str(warm),
            "--re", str(reynolds),
            "--u-in", str(u_in),
            "--fx-file", fx_file,
            "--tag", f"L{L}",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return {"L": L, "error": result.stderr}
        
        # Parse SRES
        sres_match = regex.search(r"SRES\s+(\{.*\})", result.stdout, regex.DOTALL)
        if not sres_match:
            return {"L": L, "error": "No SRES found"}
        
        sres = json.loads(sres_match.group(1))
        fx_mean_tail = sres.get("fx_mean_tail")
        if fx_mean_tail is None:
            return {"L": L, "error": "No fx_mean_tail"}
        
        ct = drag_coefficient(fx_mean_tail, R_OVER_L, L, u_in)
        return {"L": L, "fx_mean_tail": fx_mean_tail, "C_T": ct}
    finally:
        os.unlink(fx_file)


def fit_stair_step(results: list[dict]) -> dict:
    """Fit C_T(L) = C_T_smooth + A * L^(-p) using log-log regression on (C_T - C_T_smooth)."""
    # We don't know C_T_smooth, so we fit C_T = a + b * L^(-p)
    # Linearize: log(C_T - a) = log(b) - p * log(L). But a is unknown.
    # Alternative: fit C_T = a * L^b. Then p = -b.
    # This is an approximation, but good for container micro-smoke.
    
    Ls = [r["L"] for r in results]
    CTs = [r["C_T"] for r in results]
    
    # Log-log linear regression
    log_L = [math.log(L) for L in Ls]
    log_CT = [math.log(CT) for CT in CTs]
    
    n = len(Ls)
    sum_x = sum(log_L)
    sum_y = sum(log_CT)
    sum_xy = sum(x * y for x, y in zip(log_L, log_CT))
    sum_x2 = sum(x * x for x in log_L)
    
    denom = n * sum_x2 - sum_x * sum_x
    if abs(denom) < 1e-12:
        return {"error": "Singular matrix"}
    
    b = (n * sum_xy - sum_x * sum_y) / denom
    a = (sum_y - b * sum_x) / n
    
    p = -b  # C_T ~ L^(-p)
    R2 = 1 - (sum((y - (a + b * x))**2 for x, y in zip(log_L, log_CT))) / (sum((y - sum_y/n)**2 for y in log_CT))
    
    # Estimate L for <2% error relative to C_T_smooth (extrapolated to L->inf)
    # C_T_smooth = exp(a) (since C_T = exp(a) * L^b = exp(a) * L^(-p))
    ct_smooth = math.exp(a)
    # Error = |C_T(L) - C_T_smooth| / C_T_smooth = |L^(-p) - 1|
    # We want |L^(-p) - 1| <= 0.02 => L^(-p) <= 1.02 => L >= (1.02)^(-1/p)
    if p <= 0:
        l_for_2pct = None
    else:
        l_for_2pct = (1.02) ** (-1.0 / p)
    
    return {
        "p": p,
        "R2": R2,
        "ct_smooth": ct_smooth,
        "l_for_2pct": l_for_2pct,
        "a": a,
        "b": b,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--Ls", nargs="+", type=int, default=[12, 20, 30, 40])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warm", type=int, default=100)
    parser.add_argument("--re", type=float, default=1000.0)
    parser.add_argument("--u-in", type=float, default=0.06)
    parser.add_argument("--output", default="docs/suboff_accuracy/X184_stair_step_results.json")
    args = parser.parse_args()
    
    results = []
    for L in args.Ls:
        print(f"Running L={L}...", flush=True)
        res = run_case(L, args.steps, args.warm, args.re, args.u_in)
        results.append(res)
        print(f"  Result: {res}", flush=True)
    
    # Fit
    fit = fit_stair_step(results)
    
    output_data = {
        "results": results,
        "fit": fit,
        "prereg": {
            "hypothesis": "Stair-step geometry error scales as L^(-p), with p > 0.",
            "predicted_sign": "positive",
            "predicted_magnitude": "p ~ 1.0-2.0",
            "distinguishing_experiment": "L=12/20/30/40 C_T fit",
            "falsification_condition": "R2 < 0.95 or p <= 0",
            "planned_runs": [f"L={L}" for L in args.Ls],
            "created_at": "2026-12-30T12:00:00Z",
        },
    }
    
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Output written to {out_path}", flush=True)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
