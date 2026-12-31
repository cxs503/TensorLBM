#!/usr/bin/env python3
"""X256: SUBOFF bare-hull A1 anchor stationarity audit.

Analyzes the C_T time series from a SUBOFF wall-model LES run to verify
the "stationarity triad" (mean, variance, trend) required by the protocol.
Quantifies how post-hoc truncation of the averaging window affects the
C_T mean and the 5% acceptance gate.

Usage:
  python tools/suboff_accuracy/x256_audit.py --input results.json --output X256_audit.json
  python tools/suboff_accuracy/x256_audit.py --synthetic --output X256_audit.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, np.integer)):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def sliding_window_stats(
    data: np.ndarray, window_size: int, step: int = 1
) -> dict[str, np.ndarray]:
    """Compute mean, std, and linear trend slope over a sliding window."""
    n = len(data)
    if window_size > n:
        raise ValueError("window_size exceeds data length")
    
    means = []
    stds = []
    slopes = []
    
    for start in range(0, n - window_size + 1, step):
        end = start + window_size
        window = data[start:end]
        means.append(float(np.mean(window)))
        stds.append(float(np.std(window)))
        # Linear trend slope via least squares
        x = np.arange(window_size)
        slope = float(np.polyfit(x, window, 1)[0])
        slopes.append(slope)
        
    return {
        "means": np.array(means),
        "stds": np.array(stds),
        "slopes": np.array(slopes),
    }


def assess_stationarity(
    ct_series: np.ndarray,
    ct_ref: float,
    gate_pct: float = 5.0,
    min_window_steps: int = 100,
) -> dict[str, Any]:
    """Full stationarity audit for a single anchor."""
    n = len(ct_series)
    results: dict[str, Any] = {
        "total_steps": int(n),
        "gate_pct": float(gate_pct),
        "ct_ref": float(ct_ref),
        "windows": [],
        "final_verdict": "UNKNOWN",
    }
    
    # Test multiple window sizes to see convergence
    window_sizes = [min_window_steps, min(200, n // 2), n]
    
    for ws in window_sizes:
        if ws > n:
            continue
        stats = sliding_window_stats(ct_series, ws, step=ws // 4)
        last_mean = float(stats["means"][-1])
        last_std = float(stats["stds"][-1])
        last_slope = float(stats["slopes"][-1])
        
        err_pct = 100.0 * abs(last_mean - ct_ref) / ct_ref
        pass_gate = bool(err_pct <= gate_pct)
        
        results["windows"].append({
            "window_size": int(ws),
            "mean_ct": last_mean,
            "std_ct": last_std,
            "trend_slope": last_slope,
            "err_pct": float(err_pct),
            "pass_gate": pass_gate,
        })
        
    # Final verdict based on the largest window (most data)
    if results["windows"]:
        final_win = results["windows"][-1]
        results["final_verdict"] = "PASS" if final_win["pass_gate"] else "FAIL"
        results["max_shift_from_full"] = float(
            max(abs(w["mean_ct"] - results["windows"][-1]["mean_ct"]) for w in results["windows"])
        )
        
    return results


def generate_synthetic_series(n: int = 500, ct_ref: float = 0.003142) -> np.ndarray:
    """Generate a synthetic C_T series with known properties for local testing."""
    np.random.seed(42)
    # Base value close to reference with some noise and a slight trend
    base = ct_ref * 1.02  # 2% error
    noise = np.random.normal(0, ct_ref * 0.01, n)
    trend = np.linspace(0, ct_ref * 0.005, n)  # small upward trend
    return base + noise + trend


def main():
    parser = argparse.ArgumentParser(description="X256 Stationarity Audit")
    parser.add_argument("--input", type=str, help="Path to results.json with ct_series")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data for smoke test")
    parser.add_argument("--output", type=str, default="X256_audit.json", help="Output JSON path")
    parser.add_argument("--ct-ref", type=float, default=0.003142, help="Experimental C_T reference")
    args = parser.parse_args()
    
    if args.synthetic:
        ct_series = generate_synthetic_series()
        print(f"[X256] Synthetic series generated: {len(ct_series)} steps")
    elif args.input:
        with open(args.input, "r") as f:
            data = json.load(f)
        # Expecting a key like 'ct_series' or 'force_history'
        ct_series = np.array(data.get("ct_series", data.get("force_history", [])))
        if len(ct_series) == 0:
            print("[X256] ERROR: No ct_series found in input", file=sys.stderr)
            sys.exit(1)
        print(f"[X256] Loaded series: {len(ct_series)} steps")
    else:
        print("[X256] ERROR: Provide --input or --synthetic", file=sys.stderr)
        sys.exit(1)
        
    audit = assess_stationarity(ct_series, args.ct_ref)
    
    # Write JSON
    out_path = Path(args.output)
    with open(out_path, "w") as f:
        json.dump(audit, f, indent=2, cls=NumpyEncoder)
    print(f"[X256] Audit written to {out_path}")
    
    # Write Markdown summary
    md_path = out_path.with_suffix(".md")
    with open(md_path, "w") as f:
        f.write(f"# X256 Stationarity Audit Report\n\n")
        f.write(f"## Summary\n")
        f.write(f"- Total steps: {audit['total_steps']}\n")
        f.write(f"- C_T ref: {audit['ct_ref']}\n")
        f.write(f"- Gate: {audit['gate_pct']}%\n")
        f.write(f"- Verdict: {audit['final_verdict']}\n\n")
        f.write(f"## Window Analysis\n")
        f.write("| Window Size | Mean C_T | Std C_T | Trend Slope | Err % | Pass Gate |\n")
        f.write("|-------------|----------|---------|-------------|-------|-----------|\n")
        for w in audit["windows"]:
            f.write(f"| {w['window_size']} | {w['mean_ct']:.6f} | {w['std_ct']:.6f} | {w['trend_slope']:.2e} | {w['err_pct']:.2f}% | {'PASS' if w['pass_gate'] else 'FAIL'} |\n")
        if "max_shift_from_full" in audit:
            f.write(f"\n- Max shift from largest window: {audit['max_shift_from_full']:.6f}\n")
    print(f"[X256] Markdown report written to {md_path}")


if __name__ == "__main__":
    main()
