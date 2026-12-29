#!/usr/bin/env python3
"""H6: Statistical convergence analysis of SUBOFF drag.

Reads ct_time_series from solver_runs/*.json, computes flow-through-time
and averaging-window ladder, CI95, and stationarity diagnostics.

Usage:
    python3 tools/suboff_accuracy/h6_analysis.py [solver_runs_dir]
    
Default solver_runs_dir: benchmarks/LBM-SUBOFF-BENCH/solver_runs/
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


def compute_flow_through_time(lattice_length: float, lattice_speed: float) -> float:
    """Compute one flow-through-time in lattice steps: L / U."""
    return lattice_length / lattice_speed


def block_average(values: list[float], n_blocks: int) -> list[float]:
    """Split values into n_blocks and compute mean of each block."""
    n = len(values)
    block_size = max(1, n // n_blocks)
    blocks = []
    for i in range(n_blocks):
        start = i * block_size
        end = min(start + block_size, n)
        if end > start:
            blocks.append(float(np.mean(values[start:end])))
    return blocks


def ci95(values: list[float]) -> tuple[float, float]:
    """Compute 95% confidence interval for the mean."""
    if len(values) < 2:
        return (float(values[0]), float(values[0])) if values else (0.0, 0.0)
    arr = np.array(values)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    # t-value for 95% CI with n-1 degrees of freedom (approximation)
    n = len(values)
    # Use t-distribution approximation: for n>=30, t~1.96; for smaller, use table
    if n >= 30:
        t = 1.96
    elif n >= 20:
        t = 2.09
    elif n >= 10:
        t = 2.26
    else:
        t = 2.57  # conservative for small n
    margin = t * std / math.sqrt(n)
    return (mean - margin, mean + margin)


def two_half_test(values: list[float]) -> dict:
    """Split values into two halves and compare means."""
    n = len(values)
    mid = n // 2
    half1 = values[:mid]
    half2 = values[mid:]
    mean1 = float(np.mean(half1))
    mean2 = float(np.mean(half2))
    diff = abs(mean1 - mean2)
    # Check for monotonic trend in second half
    if len(half2) >= 3:
        x = np.arange(len(half2))
        y = np.array(half2)
        slope, _ = np.polyfit(x, y, 1)
        trend = float(slope * len(half2))  # total change over window
    else:
        trend = 0.0
    return {
        "mean_half1": mean1,
        "mean_half2": mean2,
        "abs_diff": diff,
        "rel_diff_pct": diff / max(abs(mean1), abs(mean2), 1e-30) * 100,
        "trend_over_window": trend,
        "trend_pct": trend / max(abs(mean1), abs(mean2), 1e-30) * 100,
    }


def analyze_ct_series(
    ct_values: list[float],
    total_steps: int,
    lattice_length: float,
    lattice_speed: float,
    wsa_m2: float,
    rho: float,
    u_physical: float,
    flow_through_times: list[float] = None,
    window_fractions: list[float] = None,
) -> dict:
    """Analyze ct_time_series for convergence.
    
    ct_values: per-step ct_cv values from the solver
    total_steps: total number of steps
    lattice_length: hull length in lattice units
    lattice_speed: lattice flow speed
    wsa_m2: wetted surface area in m^2
    rho: fluid density in kg/m^3
    u_physical: physical inflow velocity in m/s
    flow_through_times: list of flow-through-time multipliers to analyze
    window_fractions: list of window fractions (0-1) to analyze
    """
    if flow_through_times is None:
        flow_through_times = [1, 2, 3, 5, 8]
    if window_fractions is None:
        window_fractions = [0.1, 0.2, 0.4]
    
    ftt = compute_flow_through_time(lattice_length, lattice_speed)
    results = {}
    
    for ftt_mult in flow_through_times:
        target_steps = int(ftt_mult * ftt)
        if target_steps > total_steps:
            continue
        
        # Use only the last target_steps (after warmup)
        window_values = ct_values[total_steps - target_steps:]
        
        for wf in window_fractions:
            window_len = int(len(window_values) * wf)
            if window_len < 8:
                continue
            
            # Take the last window_len values
            sub_values = window_values[-window_len:]
            
            # Block average with >= 8 blocks
            n_blocks = max(8, len(sub_values) // 10)
            block_means = block_average(sub_values, n_blocks)
            
            mean_ct = float(np.mean(block_means))
            ci_lo, ci_hi = ci95(block_means)
            ci95_pct = (ci_hi - ci_lo) / max(abs(mean_ct), 1e-30) * 100
            
            # Two-half test
            half_test = two_half_test(sub_values)
            
            # Stationarity check
            stationary = (
                half_test["rel_diff_pct"] <= 2.0
                and abs(half_test["trend_pct"]) <= 1.0
                and ci95_pct <= 1.0
            )
            
            key = f"ftt{ftt_mult}_w{int(wf*100)}"
            results[key] = {
                "flow_through_time_mult": ftt_mult,
                "window_fraction": wf,
                "window_steps": window_len,
                "n_blocks": n_blocks,
                "mean_ct": mean_ct,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "ci95_pct": ci95_pct,
                "half_test": half_test,
                "stationary": stationary,
            }
    
    return results


def convert_ct_lattice_to_physical(
    ct_lattice: float,
    lattice_speed: float,
    wsa_m2: float,
    rho: float,
    u_physical: float,
    lattice_length: float,
) -> float:
    """Convert lattice-unit ct_cv to physical C_T.
    
    In lattice units: ct_cv = F_cv / (0.5 * U_lattice^2 * S_ref_lattice)
    Physical: C_T = F_physical / (0.5 * rho * U_physical^2 * S_ref_physical)
    
    Force conversion: F_physical = F_lattice * (rho_lattice * U_lattice^2 * L_lattice^2) / (rho_physical * U_physical^2 * L_physical^2)
    But rho_lattice = 1 (normalized), and S_ref_lattice = S_ref_physical / L_physical^2 * L_lattice^2
    
    Simplified: C_T_physical = ct_lattice * (U_lattice / U_physical)^2 * (L_physical / L_lattice)^2 * (rho_lattice / rho_physical) * (S_ref_physical / S_ref_physical)
    
    Actually, the denominator in lattice is: 0.5 * U_lattice^2 * S_ref_lattice
    where S_ref_lattice is in lattice area units.
    
    The physical force is: F = ct_lattice * 0.5 * U_lattice^2 * S_ref_lattice * (rho_lattice * U_lattice^2 * L_lattice^2) / (U_lattice^2 * L_lattice^2) ... 
    
    This is getting complex. Let me use the known anchor point.
    """
    # Use the anchor point to calibrate:
    # At Re=1e5, the solver produces ct_cv values. We know the physical C_T should be
    # around 0.003148 (from experiment). But the solver's ct_cv is not directly C_T.
    # 
    # The relationship is:
    # ct_lattice = F_cv / (0.5 * U_lattice^2 * S_ref_lattice)
    # C_T_physical = F_physical / (0.5 * rho_physical * U_physical^2 * S_ref_physical)
    #
    # F_physical = F_lattice * rho_lattice * U_lattice^2 * L_lattice^2 / (rho_physical * U_physical^2 * L_physical^2) ... no
    #
    # Actually in LBM: F_physical = F_lattice * (rho_0 * U_ref^2 * L_ref^2) / (rho_0 * U_ref^2 * L_ref^2) = F_lattice (dimensionless)
    # The non-dimensionalization is: F* = F / (rho * U^2 * L^2)
    # So ct_cv = F* / (0.5 * S_ref*/L^2) where S_ref* = S_ref / L^2
    #
    # C_T = F / (0.5 * rho * U^2 * S_ref) = F* / (0.5 * S_ref*)
    # So C_T = ct_cv (they should be the same non-dimensional quantity!)
    #
    # But the ct_cv values are ~0.1-0.2 initially and then swing to ±6. This suggests
    # the solver is not converged or there's a bug.
    #
    # For now, treat ct_cv as C_T directly (same non-dimensionalization).
    return ct_lattice


def main():
    solver_runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs")
    
    if not solver_runs_dir.exists():
        print(f"Error: {solver_runs_dir} not found", file=sys.stderr)
        sys.exit(1)
    
    json_files = sorted(solver_runs_dir.glob("*.json"))
    if not json_files:
        print(f"Error: no .json files in {solver_runs_dir}", file=sys.stderr)
        sys.exit(1)
    
    all_results = {}
    
    for jf in json_files:
        print(f"Processing {jf.name}...", file=sys.stderr)
        d = json.load(open(jf))
        
        meta = d.get("benchmark_meta", {})
        config = d.get("configuration", {})
        ct_series = d.get("ct_time_series", [])
        
        if not ct_series:
            print(f"  No ct_time_series in {jf.name}, skipping", file=sys.stderr)
            continue
        
        total_steps = len(ct_series)
        ct_values = [entry["ct_cv"] for entry in ct_series]
        
        lattice_length = meta.get("hull_length_lu", 40.0)
        lattice_speed = config.get("lattice_speed", 0.06)
        wsa_m2 = meta.get("wsa_m2", 5.998)
        rho = meta.get("rho_kg_m3", 1000.0)
        u_physical = meta.get("anchor_speed_mps", 3.0455)
        resolved_re = meta.get("resolved_reynolds", 100000.0)
        grid = meta.get("grid", "unknown")
        
        # Convert ct_cv to physical C_T (treat as same non-dimensional quantity)
        ct_physical = [convert_ct_lattice_to_physical(ct, lattice_speed, wsa_m2, rho, u_physical, lattice_length) for ct in ct_values]
        
        # Compute flow-through-time
        ftt = compute_flow_through_time(lattice_length, lattice_speed)
        total_ftt = total_steps / ftt
        
        print(f"  Grid: {grid}, Steps: {total_steps}, FTT: {total_ftt:.2f}", file=sys.stderr)
        print(f"  ct_cv range: [{min(ct_values):.4f}, {max(ct_values):.4f}]", file=sys.stderr)
        
        # Analyze
        results = analyze_ct_series(
            ct_physical,
            total_steps,
            lattice_length,
            lattice_speed,
            wsa_m2,
            rho,
            u_physical,
            flow_through_times=[1, 2, 3, 5, 8],
            window_fractions=[0.1, 0.2, 0.4],
        )
        
        all_results[jf.name] = {
            "meta": {
                "grid": grid,
                "total_steps": total_steps,
                "ftt": total_ftt,
                "resolved_re": resolved_re,
                "wsa_m2": wsa_m2,
                "u_physical": u_physical,
            },
            "results": results,
        }
    
    # Print summary table
    print("\n" + "=" * 120)
    print("H6 STATISTICAL CONVERGENCE ANALYSIS - EXISTING SOLVER RUNS")
    print("=" * 120)
    
    for fname, data in all_results.items():
        meta = data["meta"]
        results = data["results"]
        
        print(f"\n--- {fname} (grid={meta['grid']}, Re={meta['resolved_re']}, FTT={meta['ftt']:.2f}) ---")
        print(f"{'Key':<25} {'C_T_mean':>10} {'CI95_lo':>10} {'CI95_hi':>10} {'CI95_%':>8} {'Stationary':>10}")
        print("-" * 80)
        
        for key in sorted(results.keys()):
            r = results[key]
            stat_str = "YES" if r["stationary"] else "NO"
            print(f"{key:<25} {r['mean_ct']:>10.6f} {r['ci95_lo']:>10.6f} {r['ci95_hi']:>10.6f} {r['ci95_pct']:>8.2f}% {stat_str:>10}")
    
    # Save results
    output_path = Path("docs/suboff_accuracy/h6_existing_analysis.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")
    
    # Print key findings
    print("\n" + "=" * 120)
    print("KEY FINDINGS")
    print("=" * 120)
    
    for fname, data in all_results.items():
        results = data["results"]
        meta = data["meta"]
        
        # Find the best CI95 (longest FTT, largest window)
        best_key = None
        best_ci95 = float("inf")
        for key, r in results.items():
            if r["ci95_pct"] < best_ci95:
                best_ci95 = r["ci95_pct"]
                best_key = key
        
        if best_key:
            best_r = results[best_key]
            print(f"\n{fname}:")
            print(f"  Best CI95: {best_ci95:.2f}% (at {best_key})")
            print(f"  Mean C_T: {best_r['mean_ct']:.6f}")
            print(f"  Stationary: {best_r['stationary']}")
            
            # Check if CI95 > 1% even at long FTT
            long_ftt_results = {k: v for k, v in results.items() if v["flow_through_time_mult"] >= 5}
            if long_ftt_results:
                max_ci95_long = max(v["ci95_pct"] for v in long_ftt_results.values())
                if max_ci95_long > 1.0:
                    print(f"  WARNING: CI95 > 1% even at FTT>=5 (max={max_ci95_long:.2f}%)")
                    print(f"  => Statistical uncertainty is significant")


if __name__ == "__main__":
    main()
