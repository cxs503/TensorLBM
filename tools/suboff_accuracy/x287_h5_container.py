#!/usr/bin/env python3
"""X287 H5 staircase geometry error estimation (container micro-smoke)
Uses tensorlbm.suboff_validation_runner.run_suboff_d3q19_mrt_validation.
nx=20/30/40, Re=1000, Ma=0.1, 20 steps, warmup=5.
Outputs C_T, stationarity triple, and log-log OLS p/R².
"""
import json
import numpy as np
import os
import sys

from tensorlbm.suboff_validation_runner import run_suboff_d3q19_mrt_validation, SuboffValidationConfig

def run_arm(nx, n_steps=20, warmup=5, Re=1000, Ma=0.1):
    config = SuboffValidationConfig(
        nx=nx, ny=nx, nz=nx,
        n_steps=n_steps,
        warmup=warmup,
        u_in=Ma,
        re=Re,
        hull_length=4.356,
        device="cpu",
        use_wall_function=False,
        lattice="D3Q19",
        free_surface=False
    )
    print(f"Running nx={nx}...", flush=True)
    evidence = run_suboff_d3q19_mrt_validation(config)
    
    ct_series = [entry['ct'] for entry in evidence.ct_time_series]
    if not ct_series:
        print(f"  No CT series for nx={nx}", flush=True)
        return None
    
    F_mean = np.mean(ct_series)
    half = len(ct_series) // 2
    f1 = np.mean(ct_series[:half])
    f2 = np.mean(ct_series[half:])
    drift = abs(f2 - f1) / abs(f1) if f1 != 0 else 0.0
    trend = abs(np.polyfit(range(len(ct_series)), ct_series, 1)[0] * len(ct_series)) / abs(f1) if f1 != 0 else 0.0
    blocks = max(2, len(ct_series) // 5)
    block_means = [np.mean(ct_series[i*len(ct_series)//blocks:(i+1)*len(ct_series)//blocks]) for i in range(blocks)]
    ci95 = 1.96 * np.std(block_means) / np.sqrt(blocks) / abs(np.mean(block_means)) if np.mean(block_means) != 0 else 0.0
    
    stationary = bool(drift <= 0.02 and trend <= 0.01 and ci95 <= 0.01)
    
    return {
        "nx": int(nx),
        "steps": int(n_steps),
        "Re": float(Re),
        "Ma": float(Ma),
        "C_T": float(F_mean),
        "ct_time_series": [float(c) for c in ct_series],
        "stationary": stationary,
        "drift_pct": float(drift * 100),
        "trend_pct": float(trend * 100),
        "ci95_pct": float(ci95 * 100)
    }

def fit_power_law(results):
    nxs = np.array([r["nx"] for r in results])
    CTs = np.array([r["C_T"] for r in results])
    log_nx = np.log(nxs)
    log_CT = np.log(CTs)
    slope, intercept = np.polyfit(log_nx, log_CT, 1)
    p = float(-slope)
    R2 = float(1 - np.sum((log_CT - (intercept + slope * log_nx))**2) / np.sum((log_CT - np.mean(log_CT))**2))
    return p, R2

if __name__ == "__main__":
    nxs = [20, 30, 40]
    results = []
    for nx in nxs:
        res = run_arm(nx, n_steps=20, warmup=5, Re=1000, Ma=0.1)
        if res:
            results.append(res)
            print(f"  C_T={res['C_T']:.6f}, stationary={res['stationary']}, drift={res['drift_pct']:.2f}%, trend={res['trend_pct']:.2f}%, ci95={res['ci95_pct']:.2f}%", flush=True)
    
    if len(results) >= 2:
        p, R2 = fit_power_law(results)
        print(f"Power law fit: p={p:.4f}, R²={R2:.4f}", flush=True)
    else:
        p, R2 = None, None
        print("Insufficient results for fit", flush=True)
    
    output = {
        "lane": "X287",
        "hypothesis": "H5",
        "arms": results,
        "fit": {"p": p, "R2": R2},
        "verdict": "supported" if p is not None and 0.5 <= p <= 2.0 and R2 >= 0.8 else "falsified",
        "note": "Container micro-smoke, nx=20/30/40, 20 steps, Re=1000, MRT D3Q19, no wall function"
    }
    
    os.makedirs("docs/suboff_accuracy", exist_ok=True)
    with open("docs/suboff_accuracy/X287_h5_container_results.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print("Saved to docs/suboff_accuracy/X287_h5_container_results.json", flush=True)
