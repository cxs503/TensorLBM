#!/usr/bin/env python3
"""CH-H3: Independent stationarity & period-2 diagnostics for H3-r2 results.

Reads H3-r2 result JSONs (docs/suboff_accuracy/H3R2_results/*.json),
recomputes all stationarity diagnostics independently, and checks:
  - Protocol §4 three-piece (warmup, half-window drift, CI95)
  - Period-2 detection (odd/even subsequence means, sign-flip rate, Nyquist)
  - Sensitivity to window size and CI threshold

Does NOT import h3r2_run.py or h3r2_analyse.py.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


def safe_json(obj):
    """Recursively convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: safe_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [safe_json(v) for v in obj]
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return safe_json(obj.tolist())
    return obj


def load_result(path: Path) -> dict:
    """Load a single H3-r2 result JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def extract_ct_series(result: dict) -> list[float]:
    """Extract ct_cv values from ct_time_series (post-warmup)."""
    ts = result.get("ct_time_series", [])
    return [float(e["ct_cv"]) for e in ts if "ct_cv" in e and math.isfinite(float(e["ct_cv"]))]


def protocol_stationarity(vals: list[float], flow_through: float) -> dict:
    """Protocol §4 three-piece: warmup, half-window drift, CI95."""
    if not vals:
        return {"n_samples": 0, "mean": None, "half_mean_drift_pct": None,
                "ci95_pct": None, "n_blocks": 0, "stationary": False,
                "note": "no finite samples"}

    block = max(int(flow_through), 1)
    n_blocks = len(vals) // block
    mean = float(sum(vals) / len(vals))

    if n_blocks < 2:
        return {"n_samples": len(vals), "mean": mean,
                "half_mean_drift_pct": None, "ci95_pct": None,
                "n_blocks": n_blocks, "stationary": False,
                "note": f"fewer than 2 flow-through blocks (block={block})"}

    bmeans = [sum(vals[i*block:(i+1)*block]) / block for i in range(n_blocks)]
    half = n_blocks // 2
    early = sum(bmeans[:half]) / half
    late = sum(bmeans[half:]) / (n_blocks - half)
    half_drift = abs(late - early) / abs(mean) * 100.0 if mean else float('inf')

    # Linear trend
    x = list(range(n_blocks))
    xm = (n_blocks - 1) / 2.0
    denom = sum((i - xm)**2 for i in x)
    slope = (sum((i - xm) * (bm - mean) for i, bm in enumerate(bmeans)) / denom
             if denom > 0 else float('inf'))
    trend = abs(slope) * max(n_blocks - 1, 1) / abs(mean) * 100.0 if mean else float('inf')

    # CI95 by block means
    if n_blocks >= 2:
        var = sum((bm - mean)**2 for bm in bmeans) / (n_blocks - 1)
        se = math.sqrt(var / n_blocks) / abs(mean) * 100.0 if mean else float('inf')
        # Student-t approximation
        dof = n_blocks - 1
        if dof >= 30:
            t = 1.96
        elif dof >= 10:
            t = 2.228
        elif dof >= 5:
            t = 2.571
        else:
            t = 3.182
        ci95 = t * se
    else:
        ci95 = float('inf')

    stationary = (half_drift <= 2.0 and trend <= 1.0 and ci95 <= 1.0)

    return {
        "n_samples": len(vals),
        "mean": mean,
        "half_mean_drift_pct": round(half_drift, 4),
        "linear_trend_pct": round(trend, 4),
        "ci95_pct": round(ci95, 4),
        "n_blocks": n_blocks,
        "block_size": block,
        "stationary": stationary,
        "note": "" if stationary else f"drift={half_drift:.2f}% trend={trend:.2f}% ci95={ci95:.2f}%"
    }


def period2_diagnostics(vals: list[float]) -> dict:
    """Period-2 detection: odd/even means, sign-flip rate, Nyquist power."""
    if len(vals) < 4:
        return {"period2": False, "odd_mean": None, "even_mean": None,
                "odd_even_diff_pct": None, "sign_flip_rate": None,
                "nyquist_power_frac": None, "dominant_period_steps": None,
                "dominant_period_power_frac": 0.0,
                "note": "too few samples"}

    odd = vals[::2]
    even = vals[1::2]
    odd_mean = sum(odd) / len(odd)
    even_mean = sum(even) / len(even)
    overall_mean = sum(vals) / len(vals)
    scale = abs(overall_mean) if abs(overall_mean) > 1e-30 else 1.0
    odd_even_diff_pct = abs(odd_mean - even_mean) / scale * 100.0

    # Sign-flip rate in consecutive differences
    diffs = [vals[i+1] - vals[i] for i in range(len(vals)-1)]
    sign_flips = sum(1 for i in range(len(diffs)-1) if diffs[i] * diffs[i+1] < 0)
    sign_flip_rate = sign_flips / (len(diffs) - 1) if len(diffs) > 1 else 0

    # FFT-based period detection (using original array length, not padded)
    n = len(vals)
    arr = np.asarray(vals, dtype=np.float64)
    centered = arr - arr.mean()

    # Use FFT size that's a power of 2 >= n for efficiency
    fft_size = 1 << (n - 1).bit_length()
    if fft_size < n:
        fft_size *= 2

    transform = np.fft.rfft(centered, n=fft_size)
    freqs = np.fft.rfftfreq(fft_size)
    power = np.abs(transform) ** 2
    power[0] = 0.0  # Remove DC

    # Find peak frequency (excluding DC and Nyquist if it's just aliasing)
    candidates = np.arange(1, len(power))
    if candidates.size and float(power[candidates].sum()) > 0:
        peak_idx = int(candidates[np.argmax(power[candidates])])
        peak_freq = freqs[peak_idx]
        if peak_freq > 0:
            dominant_period = 1.0 / peak_freq
        else:
            dominant_period = float('inf')
        dom_power_frac = float(power[peak_idx] / power[candidates].sum())
    else:
        dominant_period = None
        dom_power_frac = 0.0

    # Nyquist power fraction (period = 2 samples)
    nyquist_freq = 0.5  # Nyquist frequency for any sampling rate
    nyquist_idx = np.argmin(np.abs(freqs - nyquist_freq))
    nyquist_power = power[nyquist_idx]
    total_power = float(power[1:].sum())
    nyquist_frac = nyquist_power / total_power if total_power > 0 else 0.0

    # Autocorrelation zero-crossing lag
    if n >= 2:
        autocov = np.correlate(centered, centered, mode='full')[n-1:]
        if autocov[0] > 0:
            autocorr = autocov / autocov[0]
            nonpos = np.flatnonzero(autocorr[1:] <= 0.0)
            zc_lag = int(nonpos[0]) + 1 if nonpos.size else n
        else:
            zc_lag = 1
    else:
        zc_lag = 1

    # Period-2 verdict: odd/even diff > 5% AND sign_flip_rate > 0.5 AND nyquist_frac > 0.3
    is_period2 = (odd_even_diff_pct > 5.0 and sign_flip_rate > 0.5 and nyquist_frac > 0.3)

    return {
        "period2": is_period2,
        "odd_mean": round(odd_mean, 8),
        "even_mean": round(even_mean, 8),
        "odd_even_diff_pct": round(odd_even_diff_pct, 4),
        "sign_flip_rate": round(sign_flip_rate, 4),
        "nyquist_power_frac": round(nyquist_frac, 4),
        "autocorrelation_zero_crossing_lag": zc_lag,
        "dominant_period_steps": round(dominant_period, 4) if dominant_period is not None and not math.isinf(dominant_period) else None,
        "dominant_period_power_frac": round(dom_power_frac, 4),
        "note": "" if is_period2 else f"odd_even_diff={odd_even_diff_pct:.2f}% flip_rate={sign_flip_rate:.3f} nyquist={nyquist_frac:.3f}"
    }


def sensitivity_analysis(vals: list[float], flow_through: float) -> dict:
    """Test stationarity verdict under different window sizes and CI thresholds."""
    results = {}
    for bt_mult in [0.5, 1.0, 2.0]:
        bt = max(int(flow_through * bt_mult), 1)
        stat = protocol_stationarity(vals, bt)
        results[f"block_mult={bt_mult}"] = stat

    for ci_thresh in [1.0, 2.0, 5.0]:
        if len(vals) > 10:
            block = max(int(flow_through), 1)
            n_blocks = len(vals) // block
            if n_blocks >= 2:
                bmeans = [sum(vals[i*block:(i+1)*block]) / block for i in range(n_blocks)]
                mean = sum(bmeans) / len(bmeans)
                var = sum((bm - mean)**2 for bm in bmeans) / (n_blocks - 1)
                se = math.sqrt(var / n_blocks) / abs(mean) * 100.0 if mean else float('inf')
                ci95 = 1.96 * se
                results[f"ci_threshold={ci_thresh}"] = {
                    "ci95_pct": round(ci95, 4),
                    "meets_ci": ci95 <= ci_thresh
                }

    return results


def analyze_run(result_path: Path) -> dict:
    """Full analysis of one H3-r2 result JSON."""
    result = load_result(result_path)
    run_id = result.get("run_id", result_path.stem)
    cfg = result.get("configuration", {})

    vals = extract_ct_series(result)
    flow_through = cfg.get("warmup_flow_through", 1.0)

    stat = protocol_stationarity(vals, flow_through)
    p2 = period2_diagnostics(vals)
    sens = sensitivity_analysis(vals, flow_through)

    # Compare with H3-r2's own stationarity report
    h3r2_stat = result.get("stationarity", {})
    h3r2_dsr = result.get("drag_stationarity_runner", {})

    return {
        "run_id": run_id,
        "configuration": {
            "re": cfg.get("re"),
            "ma": cfg.get("ma"),
            "L": cfg.get("L"),
            "precision": cfg.get("precision"),
            "collision": cfg.get("collision_kernel"),
            "wall_mode": cfg.get("wall_mode"),
            "steps": cfg.get("steps"),
            "warmup_steps": cfg.get("warmup_steps"),
        },
        "independent_stationarity": stat,
        "period2_diagnostics": p2,
        "sensitivity": sens,
        "h3r2_stationarity": {
            "stationary": h3r2_stat.get("stationary"),
            "ci95_pct": h3r2_stat.get("ci95_pct"),
            "half_mean_drift_pct": h3r2_stat.get("half_mean_drift_pct"),
        },
        "h3r2_dsr": {
            "dominant_period_steps": h3r2_dsr.get("dominant_period_steps"),
            "dominant_period_power_fraction": h3r2_dsr.get("dominant_period_power_fraction"),
            "autocorrelation_zero_crossing_lag": h3r2_dsr.get("autocorrelation_zero_crossing_lag"),
        },
        "ct_cv_mean": result.get("result", {}).get("Ct_cv"),
        "ct_fric_mean": result.get("result", {}).get("Ct_fric"),
    }


def main():
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/suboff_accuracy/H3R2_results")
    if not results_dir.exists():
        print(f"ERROR: {results_dir} not found", file=sys.stderr)
        sys.exit(1)

    results = sorted(results_dir.glob("sah3r2_*.json"))
    if not results:
        print(f"ERROR: no sah3r2_*.json in {results_dir}", file=sys.stderr)
        sys.exit(1)

    all_results = []
    for rp in results:
        print(f"Analyzing {rp.stem}...", file=sys.stderr)
        all_results.append(analyze_run(rp))

    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/suboff_accuracy/CHH3_stationarity_results.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(safe_json(all_results), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(all_results)} results to {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
