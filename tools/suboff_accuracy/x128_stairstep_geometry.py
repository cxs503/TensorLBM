#!/usr/bin/env python3
"""X128 — H5 stair-step geometry error estimation (container micro-runs).

Fits C_T_diff(L) = |C_T_hard(L) - C_T_soft(L)| / C_T_hard(L) ∝ L^(-p)
using L=20/30/40 × hard(eps=1e-6)/soft(eps=0.5) micro-runs.

Usage:
    python3 x128_stairstep_geometry.py [--L 20|30|40] [--eps 1e-6|0.5] [--steps N] [--fit] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast, drag_coefficient
from tensorlbm.suboff_cad import SuboffHullType


def run_case(L: float, eps: float, steps: int = 70, warmup: int = 20, re: float = 1000.0,
             u_in: float = 0.06, rho0: float = 1.0, tag: str = "") -> dict:
    """Run a single L/eps case and return summary + C_T."""
    cfg = SuboffFastConfig(
        L=L,
        steps=steps,
        re=re,
        u_in=u_in,
        eps=eps,
        rho0=rho0,
        warm=warmup,
        log_every=max(1, steps // 10),
        P=1,
        threads=0,
        pin="none",
        stream="slice",
        init="uniform",
        tag=tag or f"L{int(L)}_eps{eps}",
    )
    result = run_suboff_fast(cfg)
    if "error" in result:
        result["C_T"] = None
        result["C_T_error"] = result["error"][:200]
        return result

    fx_mean = result.get("fx_mean_tail")
    r_over_l = result.get("r_over_l", 0.05834)  # default for bare hull
    if fx_mean is not None and abs(fx_mean) > 1e-12:
        # Soft geometry force probe computes force on fluid (positive = thrust).
        # Negate to get force on body (negative = drag).
        # Hard geometry (eps ~ 0) bounce-back already gives body force directly.
        fx_body = fx_mean if eps < 0.1 else -fx_mean
        result["C_T"] = drag_coefficient(abs(fx_body), r_over_l, L, u_in, rho0)
    else:
        result["C_T"] = None
        result["C_T_error"] = "fx_mean_tail is None or non-positive"
    return result


def fit_power_law(Ls: list[float], diffs: list[float]) -> dict:
    """Fit ln(diff) = a - p * ln(L) and return p, R², a."""
    if len(Ls) < 2:
        return {"p": None, "R2": None, "a": None, "n": len(Ls)}
    log_L = np.log(Ls)
    log_d = np.log(np.array(diffs))
    # Linear regression: log_d = a - p * log_L
    n = len(log_L)
    sum_x = log_L.sum()
    sum_y = log_d.sum()
    sum_xy = (log_L * log_d).sum()
    sum_x2 = (log_L ** 2).sum()
    denom = n * sum_x2 - sum_x ** 2
    if abs(denom) < 1e-30:
        return {"p": None, "R2": None, "a": None, "n": n}
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    p = -slope  # diff ∝ L^(-p)
    a = intercept
    # R²
    y_mean = log_d.mean()
    ss_tot = ((log_d - y_mean) ** 2).sum()
    ss_res = ((log_d - (intercept + slope * log_L)) ** 2).sum()
    R2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"p": float(p), "R2": float(R2), "a": float(a), "n": n}


def estimate_L_for_threshold(p: float, a: float, threshold: float) -> float | None:
    """Estimate L such that diff(L) = threshold, given diff(L) = exp(a) * L^(-p)."""
    if p is None or p <= 0 or threshold <= 0:
        return None
    # exp(a) * L^(-p) = threshold => L = (exp(a) / threshold)^(1/p)
    try:
        L_est = math.exp(a / p) / (threshold ** (1.0 / p))
        return float(L_est)
    except (OverflowError, ValueError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--L", type=float, nargs="+", default=[20.0, 30.0, 40.0],
                    help="hull lengths in lattice units")
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-6, 0.5],
                    help="soft boundary band widths (hard/soft)")
    ap.add_argument("--steps", type=int, default=70, help="total steps per run")
    ap.add_argument("--warmup", type=int, default=20, help="warmup steps")
    ap.add_argument("--re", type=float, default=1000.0, help="Reynolds number")
    ap.add_argument("--u-in", type=float, default=0.06, help="inflow velocity")
    ap.add_argument("--rho0", type=float, default=1.0, help="reference density")
    ap.add_argument("--fit", action="store_true", help="fit power law and estimate L for <2%")
    ap.add_argument("--out", type=str, default="", help="output JSON file")
    args = ap.parse_args(argv)

    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    Ls = sorted(args.L)
    eps_list = sorted(args.eps)

    # Run all combinations
    results: dict[tuple[float, float], dict] = {}
    t0 = time.perf_counter()
    for L in Ls:
        for eps in eps_list:
            tag = f"L{int(L)}_eps{eps}"
            print(f"[X128] Running {tag} ...", flush=True)
            try:
                res = run_case(L=L, eps=eps, steps=args.steps, warmup=args.warmup,
                               re=args.re, u_in=args.u_in, rho0=args.rho0, tag=tag)
                results[(L, eps)] = res
                ct = res.get("C_T")
                if ct is not None:
                    print(f"  C_T = {ct:.10f}  (fx_mean_tail={res.get('fx_mean_tail'):.8f})")
                else:
                    print(f"  C_T = None ({res.get('C_T_error', 'unknown')})")
            except Exception as e:
                results[(L, eps)] = {"error": str(e)[:200], "C_T": None}
                print(f"  ERROR: {e}")
    wall_s = time.perf_counter() - t0
    print(f"[X128] All runs complete in {wall_s:.1f}s", flush=True)

    # Compute C_T differences
    diffs: list[float] = []
    L_vals: list[float] = []
    for L in Ls:
        ct_hard = results[(L, eps_list[0])].get("C_T")
        ct_soft = results[(L, eps_list[-1])].get("C_T")
        if ct_hard is not None and ct_soft is not None and ct_hard > 0 and ct_soft > 0:
            diff = abs(ct_hard - ct_soft) / ct_hard
            diffs.append(diff)
            L_vals.append(L)
            print(f"[X128] L={L}: C_T_hard={ct_hard:.10f}, C_T_soft={ct_soft:.10f}, "
                  f"diff_rel={diff:.6f}")
        else:
            print(f"[X128] L={L}: insufficient C_T data for diff")

    # Build output
    output = {
        "lane": "X128",
        "target": "H5",
        "description": "Stair-step geometry error estimation via container micro-runs",
        "runs": {},
        "diffs": {},
        "fit": None,
        "L_for_2pct": None,
        "wall_s": round(wall_s, 2),
    }

    for (L, eps), res in sorted(results.items()):
        key = f"L{int(L)}_eps{eps}"
        output["runs"][key] = {
            "L": L,
            "eps": eps,
            "C_T": res.get("C_T"),
            "fx_mean_tail": res.get("fx_mean_tail"),
            "error": res.get("error", ""),
        }

    for i, L in enumerate(L_vals):
        output["diffs"][f"L{int(L)}"] = {
            "L": L,
            "C_T_hard": results[(L, eps_list[0])].get("C_T"),
            "C_T_soft": results[(L, eps_list[-1])].get("C_T"),
            "diff_rel": diffs[i],
        }

    if len(L_vals) >= 2 and all(d > 0 for d in diffs):
        fit_result = fit_power_law(L_vals, diffs)
        output["fit"] = fit_result
        L_for_2pct = estimate_L_for_2pct = estimate_L_for_threshold(
            fit_result["p"], fit_result["a"], 0.02
        )
        output["L_for_2pct"] = L_for_2pct
        print(f"[X128] Power-law fit: p={fit_result['p']:.4f}, R²={fit_result['R2']:.6f}")
        print(f"[X128] Estimated L for <2% error: {L_for_2pct:.1f}")
    else:
        print("[X128] Insufficient data for power-law fit")

    # Write output
    if args.out:
        with open(args.out, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"[X128] Output written to {args.out}")

    # Print summary
    print(f"\n[X128] Summary:")
    print(f"  Runs: {len(results)}")
    print(f"  Diff points: {len(diffs)}")
    if output["fit"]:
        print(f"  p = {output['fit']['p']:.4f} (H5 predicts ~1.0)")
        print(f"  R² = {output['fit']['R2']:.6f}")
        print(f"  L for <2%: {output['L_for_2pct']:.1f} (H5 predicts ≥120)")
    print(f"  Wall time: {wall_s:.1f}s")

    return 0


if __name__ == "__main__":
    sys.exit(main())
