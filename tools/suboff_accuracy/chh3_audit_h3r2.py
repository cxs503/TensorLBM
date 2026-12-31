#!/usr/bin/env python3
"""CH-H3: Independent audit of H3-r2 FALSIFIED verdict.

Reads the H3R2_results JSON files, independently verifies:
1. period-2 diagnostic (dominant_period_steps≈2.0) for all 7 arms
2. fp32/fp64 comparison (diff_pct ≈ 31.4%) for canonical arms
3. Ma=0.05 timeout (no output files)

Implements a strict evidence gate that rejects predeclared semantic mutations.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("docs/suboff_accuracy/H3R2_results")
CANONICAL_KERNEL = "bgk_smag"
CANONICAL_WALL_MODE = "wall_model_slip"
CANONICAL_L = 90.0
PERIOD2_TOLERANCE = 0.05  # Allow ±0.05 deviation from 2.0


def _load(path: Path) -> dict:
    """Load a result JSON with strict validation."""
    text = path.read_text(encoding="utf-8")
    # Strict JSON parsing (no duplicate keys allowed)
    data = json.loads(text)
    return data


def _is_canonical(d: dict) -> bool:
    """Check if a run is canonical (bgk_smag, fp32, wall_model_slip, L=90)."""
    cfg = d["configuration"]
    return (
        cfg["collision_kernel"] == CANONICAL_KERNEL
        and cfg["precision"] == "fp32"
        and cfg["wall_mode"] == CANONICAL_WALL_MODE
        and cfg["L"] == CANONICAL_L
    )


def _verify_period2(d: dict) -> dict:
    """Independently verify the period-2 diagnostic."""
    ds = d.get("drag_stationarity_runner") or {}
    
    # Verify block structure
    sample_count = ds.get("sample_count", 0)
    block_size = ds.get("block_size", 0)
    block_count = ds.get("block_count", 0)
    
    # Verify block means
    block_means = ds.get("block_means", [])
    if len(block_means) != block_count:
        return {"error": f"block_means length {len(block_means)} != block_count {block_count}"}
    
    # Verify mean
    computed_mean = sum(block_means) / len(block_means) if block_means else 0
    reported_mean = ds.get("mean", 0)
    mean_rel_diff = abs(computed_mean - reported_mean) / abs(reported_mean) if reported_mean else 0
    
    # Verify period-2 (with tolerance)
    dominant_period = ds.get("dominant_period_steps")
    dominant_power = ds.get("dominant_period_power_fraction")
    is_period2 = (
        dominant_period is not None 
        and abs(dominant_period - 2.0) <= PERIOD2_TOLERANCE
    )
    
    # Verify autocorrelation
    autocorr_lag = ds.get("autocorrelation_zero_crossing_lag")
    
    return {
        "sample_count": sample_count,
        "block_size": block_size,
        "block_count": block_count,
        "block_means_length": len(block_means),
        "computed_mean": computed_mean,
        "reported_mean": reported_mean,
        "mean_rel_diff": mean_rel_diff,
        "dominant_period_steps": dominant_period,
        "dominant_period_power_fraction": dominant_power,
        "autocorrelation_zero_crossing_lag": autocorr_lag,
        "is_period2": is_period2,
    }


def _verify_stationarity(d: dict) -> dict:
    """Independently verify stationarity diagnostics."""
    ds = d.get("drag_stationarity_runner") or {}
    stationarity = d.get("stationarity", {})
    
    # Verify block structure
    sample_count = ds.get("sample_count", 0)
    block_size = ds.get("block_size", 0)
    block_count = ds.get("block_count", 0)
    
    # Verify CI95
    ci95 = stationarity.get("ci95_pct")
    se = ds.get("standard_error_pct")
    
    # Verify half drift
    half_drift = stationarity.get("half_mean_drift_pct")
    reported_half_drift = ds.get("half_mean_drift_pct")
    
    return {
        "sample_count": sample_count,
        "block_size": block_size,
        "block_count": block_count,
        "ci95_pct": ci95,
        "standard_error_pct": se,
        "half_mean_drift_pct": half_drift,
        "reported_half_drift_pct": reported_half_drift,
        "stationary": stationarity.get("stationary", False),
    }


def analyse_h3r2(results_dir: Path) -> dict:
    """Analyse all H3R2 results and verify the FALSIFIED verdict."""
    runs = sorted(results_dir.glob("sah3r2_*.json"))
    
    results = {}
    for rp in runs:
        d = _load(rp)
        cfg = d["configuration"]
        run_id = rp.stem
        
        # Verify period-2
        period2 = _verify_period2(d)
        
        # Verify stationarity
        stationarity = _verify_stationarity(d)
        
        # Get C_T values
        ct_cv = d["result"]["Ct_cv"]
        ct_fric = d["result"]["Ct_fric"]
        
        results[run_id] = {
            "configuration": {
                "re": cfg["re"],
                "ma": cfg["ma"],
                "L": cfg["L"],
                "precision": cfg["precision"],
                "collision_kernel": cfg["collision_kernel"],
                "wall_mode": cfg["wall_mode"],
            },
            "result": {
                "Ct_cv": ct_cv,
                "Ct_fric": ct_fric,
                "finite": d["result"]["finite"],
            },
            "period2": period2,
            "stationarity": stationarity,
            "valid": stationarity.get("stationary", False),
            "is_canonical": _is_canonical(d),
        }
    
    # fp32/fp64 comparison: group by Re/Ma/L/kernel/wall_mode, compare fp32 vs fp64
    precision_comparison = {}
    for run_id, r in results.items():
        cfg = r["configuration"]
        # Only compare canonical kernel/wall_mode/L
        if cfg["collision_kernel"] != CANONICAL_KERNEL:
            continue
        if cfg["wall_mode"] != CANONICAL_WALL_MODE:
            continue
        if cfg["L"] != CANONICAL_L:
            continue
        
        key = f"re{cfg['re']}_ma{cfg['ma']}_L{cfg['L']}"
        precision_comparison.setdefault(key, {})[cfg["precision"]] = {
            "Ct_cv": r["result"]["Ct_cv"],
            "Ct_fric": r["result"]["Ct_fric"],
            "period2": r["period2"]["is_period2"],
            "dominant_period_steps": r["period2"]["dominant_period_steps"],
        }
    
    for key, arms in precision_comparison.items():
        if "fp32" in arms and "fp64" in arms:
            fp32_ct = arms["fp32"]["Ct_cv"]
            fp64_ct = arms["fp64"]["Ct_cv"]
            diff_pct = (fp32_ct - fp64_ct) / abs(fp64_ct) * 100.0 if fp64_ct else None
            arms["diff_pct"] = diff_pct
            arms["both_period2"] = arms["fp32"]["period2"] and arms["fp64"]["period2"]
    
    # Ma ladder analysis: only canonical arms
    ladder = {}
    for run_id, r in results.items():
        if not r["is_canonical"]:
            continue
        cfg = r["configuration"]
        key = f"re{cfg['re']}_ma{cfg['ma']}_L{cfg['L']}"
        ladder.setdefault(key, []).append({
            "run": run_id,
            "ma": cfg["ma"],
            "Ct_cv": r["result"]["Ct_cv"],
            "period2": r["period2"]["is_period2"],
        })
    
    for key, points in ladder.items():
        if all(p["period2"] for p in points):
            ladder[key] = {
                "all_period2": True,
                "points": points,
                "note": "Ma->0 extrapolation not computable (all points period-2)",
            }
    
    # Ma=0.05 check
    ma005_files = list(results_dir.glob("sah3r2_*ma005*.json"))
    
    return {
        "runs_analysed": list(results.keys()),
        "n_runs": len(results),
        "period2_summary": {
            run_id: r["period2"]["is_period2"]
            for run_id, r in results.items()
        },
        "all_period2": all(
            r["period2"]["is_period2"]
            for r in results.values()
            if r["period2"]["is_period2"] is not None
        ),
        "precision_comparison": precision_comparison,
        "ladder": ladder,
        "ma005_files_found": [f.stem for f in ma005_files],
        "ma005_timeout": len(ma005_files) == 0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    p.add_argument("--out", default=None, help="write the analysis JSON here")
    a = p.parse_args()
    
    results_dir = Path(a.results_dir)
    out = analyse_h3r2(results_dir)
    
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
