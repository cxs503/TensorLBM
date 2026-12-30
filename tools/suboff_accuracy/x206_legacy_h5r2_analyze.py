#!/usr/bin/env python3
"""Frozen legacy H5-r2 analysis functions used only by the X206 audit.

Source commit: 0739176febaee985fd10dab7b8564eac796d4ead
Source path: tools/suboff_accuracy/h5r2_analyze.py
Source SHA256: 9d7ffa76f62ada02ee983eb8b09445628722d5e5c32906d904ecfc30aef761bb

The three function bodies below are extracted verbatim.  This module is not a
production analyzer and must not be imported by solver code.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

def _load_runs(results_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(results_dir.glob("sah5r2_*.json")):
        if any(tag in path.stem for tag in ("_python", "_even", "pilot", "invalid")):
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if data.get("status") not in ("ok", "partial"):
            continue
        if data.get("parameters", {}).get("smoke_steps") is not None:
            continue
        data["_source_path"] = str(path)
        runs.append(data)
    return runs

def _pair_delta(runs: Iterable[dict], re: float, ma: float, length: float) -> dict | None:
    selected = [
        run
        for run in runs
        if run["parameters"]["Re"] == re
        and run["parameters"]["Ma"] == ma
        and run["parameters"]["L_lat"] == length
    ]
    stair = next((run for run in selected if run["parameters"]["wall_treatment"] == "stair"), None)
    bfl = next((run for run in selected if run["parameters"]["wall_treatment"] == "bfl"), None)
    if stair is None or bfl is None:
        return None
    ct_stair = stair["force"]["C_T"]
    ct_bfl = bfl["force"]["C_T"]
    if ct_stair is None or ct_bfl is None or ct_bfl == 0.0:
        return None
    return {
        "Re": re,
        "Ma": ma,
        "L": length,
        "C_T_stair": ct_stair,
        "C_T_BFL": ct_bfl,
        "delta_abs": abs(ct_stair - ct_bfl),
        "delta_rel": abs(ct_stair - ct_bfl) / abs(ct_bfl),
        "delta_signed_rel": (ct_stair - ct_bfl) / ct_bfl,
        "stair_stationary": stair["stationarity"]["stationary"],
        "bfl_stationary": bfl["stationarity"]["stationary"],
        "stair_ci95_pct": stair["stationarity"]["ci95_half_width_pct"],
        "bfl_ci95_pct": bfl["stationarity"]["ci95_half_width_pct"],
        "stair_run_id": stair["run_id"],
        "bfl_run_id": bfl["run_id"],
    }

def _fit_delta(points: list[dict], seed: int = 20261230) -> dict:
    lengths = np.asarray([point["L"] for point in points], dtype=np.float64)
    deltas = np.asarray([point["delta_rel"] for point in points], dtype=np.float64)
    if len(points) < 2 or np.any(deltas <= 0.0):
        return {"status": "insufficient_data", "n": len(points), "points": points}
    x = np.log(lengths)
    y = np.log(deltas)
    design = np.column_stack((np.ones_like(x), x))
    coeff, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    intercept, slope = (float(value) for value in coeff)
    fitted = design @ coeff
    residual = y - fitted
    ss_res = float(residual @ residual)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    dof = len(points) - 2
    covariance = None
    slope_se = None
    slope_ci95 = None
    critical_median = None
    critical_ci95 = None
    if dof > 0 and ss_res > 0.0:
        covariance = (ss_res / dof) * np.linalg.inv(design.T @ design)
        slope_se = math.sqrt(max(0.0, float(covariance[1, 1])))
        t95 = 12.706 if dof == 1 else 1.96
        slope_ci95 = [slope - t95 * slope_se, slope + t95 * slope_se]
    if slope < 0.0:
        critical_median = math.exp((math.log(0.02) - intercept) / slope)
        if covariance is not None:
            rng = np.random.default_rng(seed)
            draws = rng.multivariate_normal(coeff, covariance, size=20000)
            valid = draws[:, 1] < 0.0
            critical_draws = np.exp((math.log(0.02) - draws[valid, 0]) / draws[valid, 1])
            if critical_draws.size:
                critical_ci95 = [
                    float(np.quantile(critical_draws, 0.025)),
                    float(np.quantile(critical_draws, 0.975)),
                ]
    c_fixed_samples = deltas * lengths
    c_fixed = float(np.mean(c_fixed_samples))
    c_fixed_se = float(np.std(c_fixed_samples, ddof=1) / math.sqrt(len(points))) if len(points) > 1 else None
    t95 = 12.706 if len(points) == 3 else 1.96
    return {
        "status": "ok",
        "n": len(points),
        "model": "log(delta) = intercept + slope * log(L)",
        "intercept": intercept,
        "slope": slope,
        "slope_standard_error": slope_se,
        "slope_ci95": slope_ci95,
        "r_squared": r_squared,
        "critical_L_at_2pct": critical_median,
        "critical_L_at_2pct_ci95": critical_ci95,
        "critical_L_uncertainty_method": "delta-method multivariate normal draw, 20000 samples, fixed seed",
        "fixed_slope_minus_one": {
            "coefficient_c": c_fixed,
            "coefficient_standard_error": c_fixed_se,
            "critical_L_at_2pct": c_fixed / 0.02,
            "critical_L_at_2pct_ci95": [
                (c_fixed - t95 * c_fixed_se) / 0.02,
                (c_fixed + t95 * c_fixed_se) / 0.02,
            ]
            if c_fixed_se is not None
            else None,
        },
        "hypothesis_checks": {
            "slope_ci95_includes_minus_one": bool(
                slope_ci95 is not None and slope_ci95[0] <= -1.0 <= slope_ci95[1]
            ),
            "critical_L_median_ge_120": bool(critical_median is not None and critical_median >= 120.0),
            "measured_delta_at_L120_le_2pct": bool(
                any(point["L"] == 120 and point["delta_rel"] <= 0.02 for point in points)
            ),
        },
        "points": points,
    }
