#!/usr/bin/env python3
"""H3-r2: analyse the Ma-ladder / precision results into the report tables.

Reads the per-run JSON files under ``docs/suboff_accuracy/H3R2_results/``,
builds the C_T(Ma) ladder for each Re (canonical bgk_smag/fp32/L=90 runs
only), fits a quadratic in Ma^2, extrapolates to Ma->0, and reports the
fp32/fp64 comparison.  Zero hand-copying: every number is read from the run
JSONs or from the frozen Table 14 reference.

The period-2 instability is the dominant finding: every run at the
intermediate anchors (Re=1e5/1e6, L=90, tau-0.5 ~ 1e-4..1e-5) shows a
dominant period-2 mode in the control-volume force, so no C_T is stationary
or physical.  The ladder fit is therefore reported as "not computable" and
the per-point C_T is flagged ``not_valid``.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

MAIN_ANCHOR_RE = 1.1647e7
MAIN_ANCHOR_CT = 0.003142
CANONICAL_KERNEL = "bgk_smag"
CANONICAL_WALL_MODE = "wall_model_slip"
CANONICAL_L = 90.0


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _quad_fit(ma: list[float], ct: list[float]) -> dict:
    """Fit C_T = a + b*Ma^2 (quadratic in Ma, no linear term) by least
    squares.  Returns None-valued coefficients when <3 points or when the
    points are not valid (period-2)."""
    n = len(ma)
    if n < 3:
        return {"a": None, "b": None, "n": n, "note": "need >=3 points"}
    x = [m * m for m in ma]
    xm = sum(x) / n
    ym = sum(ct) / n
    sxx = sum((xi - xm) ** 2 for xi in x)
    sxy = sum((xi - xm) * (yi - ym) for xi, yi in zip(x, ct))
    b = sxy / sxx if sxx > 0 else None
    a = ym - b * xm if b is not None else None
    resid = [yi - (a + b * xi) for xi, yi in zip(x, ct)] if a is not None else None
    rms = math.sqrt(sum(r * r for r in resid) / n) if resid else None
    return {"a": a, "b": b, "n": n, "rms": rms, "ct_ma0": a}


def _period2_flag(d: dict) -> dict:
    """Return the period-2 diagnostic from the drag-stationarity runner."""
    ds = d.get("drag_stationarity_runner") or {}
    return {
        "dominant_period_steps": ds.get("dominant_period_steps"),
        "dominant_period_power_fraction": ds.get("dominant_period_power_fraction"),
        "autocorrelation_zero_crossing_lag": ds.get("autocorrelation_zero_crossing_lag"),
    }


def _is_canonical(d: dict) -> bool:
    cfg = d["configuration"]
    return (
        cfg["collision_kernel"] == CANONICAL_KERNEL
        and cfg["precision"] == "fp32"
        and cfg["wall_mode"] == CANONICAL_WALL_MODE
        and cfg["L"] == CANONICAL_L
    )


def analyse(results_dir: Path) -> dict:
    runs = sorted(results_dir.glob("sah3r2_*.json"))
    # canonical ladder runs: bgk_smag + fp32 + wall_model_slip + L=90
    ladder_runs = [rp for rp in runs if _is_canonical(_load(rp))]
    by_re: dict[float, dict[float, dict]] = {}
    for rp in ladder_runs:
        d = _load(rp)
        cfg = d["configuration"]
        re = cfg["re"]
        ma = cfg["ma"]
        by_re.setdefault(re, {})[ma] = {
            "ct": d["result"]["Ct_cv"],
            "ct_fric": d["result"]["Ct_fric"],
            "run": rp.stem,
            "stationary": d["stationarity"]["stationary"],
            "ci95_pct": d["stationarity"]["ci95_pct"],
            "half_drift_pct": d["stationarity"]["half_mean_drift_pct"],
            "tau_minus_half": cfg["tau_minus_half"],
            "precision": cfg["precision"],
            "steps": cfg["steps"],
            "warmup_flow_through": cfg["warmup_flow_through"],
            "wall_s": d["result"]["wall_s"],
            "period2": _period2_flag(d),
            "valid": d["stationarity"]["stationary"],
        }

    ladder = {}
    for re in sorted(by_re):
        mas = sorted(by_re[re])
        cts = [by_re[re][m]["ct"] for m in mas]
        valid = all(by_re[re][m]["valid"] for m in mas)
        fit = _quad_fit(mas, cts) if len(mas) >= 3 and valid else None
        ct_ma0 = fit["ct_ma0"] if fit else None
        err_ma01 = (
            (by_re[re][0.1]["ct"] - ct_ma0) / ct_ma0 * 100.0
            if ct_ma0 and 0.1 in by_re[re]
            else None
        )
        ladder[re] = {
            "points": {m: by_re[re][m] for m in mas},
            "fit": fit,
            "ct_ma0": ct_ma0,
            "err_ma01_pct_vs_extrapolated": err_ma01,
            "fit_computable": fit is not None,
            "note": (
                "all ladder points period-2 / not stationary -> "
                "Ma->0 extrapolation not computable on this configuration"
                if not valid
                else ""
            ),
        }

    # fp32/fp64 comparison: same Re/Ma, bgk_smag, fp32 vs fp64
    precision = {}
    for rp in runs:
        d = _load(rp)
        cfg = d["configuration"]
        if cfg["collision_kernel"] != CANONICAL_KERNEL:
            continue
        key = f"re{cfg['re']:g}_ma{cfg['ma']:g}_L{cfg['L']:g}"
        precision.setdefault(key, {})[cfg["precision"]] = {
            "ct": d["result"]["Ct_cv"],
            "ct_fric": d["result"]["Ct_fric"],
            "run": rp.stem,
            "stationary": d["stationarity"]["stationary"],
            "tau_minus_half": cfg["tau_minus_half"],
            "wall_s": d["result"]["wall_s"],
            "period2": _period2_flag(d),
        }
    for key in precision:
        if "fp32" in precision[key] and "fp64" in precision[key]:
            a = precision[key]["fp32"]["ct"]
            b = precision[key]["fp64"]["ct"]
            precision[key]["diff_pct"] = (
                (a - b) / abs(b) * 100.0 if b and abs(b) > 1e-30 else None
            )
            precision[key]["both_period2"] = (
                precision[key]["fp32"]["period2"]["dominant_period_steps"] == 2
                and precision[key]["fp64"]["period2"]["dominant_period_steps"] == 2
            )

    return {
        "main_anchor": {"re": MAIN_ANCHOR_RE, "ct": MAIN_ANCHOR_CT},
        "ladder": ladder,
        "precision": precision,
        "runs_analysed": [rp.stem for rp in runs],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", default="docs/suboff_accuracy/H3R2_results")
    p.add_argument("--out", default=None, help="write the analysis JSON here")
    a = p.parse_args()
    out = analyse(Path(a.results_dir))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
