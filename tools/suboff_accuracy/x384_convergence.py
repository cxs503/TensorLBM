#!/usr/bin/env python3
"""X384: convergence analysis of the two-arm C_T block means (no new compute).

The 10-FTT runs end before the frozen protocol-4 triad passes (both arms still
relaxing from the rest initial condition).  This tool quantifies the decay of
the 1-FTT block means with a two-parameter exponential
    C_T(k) = C_inf + A * exp(-k/tau),  k = 1..8 (sampling blocks),
fit by grid search over C_inf (no scipy dependency), and reports:
  - per-block means and the per-block arm difference,
  - asymptotic C_T per arm and the asymptotic difference,
  - the block index at which the remaining decay (C_T(k)-C_inf) drops below
    1% of C_inf (i.e. where the trend gate would start to be satisfiable).

Usage:
    python tools/suboff_accuracy/x384_convergence.py \
        --armA work/x384_armA.json --armB work/x384_armB.json --out work/x384_convergence.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def block_means(ct: list[float], warmup: int, ftt: float) -> list[float]:
    block = int(ftt)
    window = ct[warmup:]
    n = len(window) // block
    return [sum(window[i * block : (i + 1) * block]) / block for i in range(n)]


def fit_exponential(blocks: list[float]) -> dict:
    """Fit C_T(k) = C_inf + A*exp(-k/tau), k=1..n, by grid search over C_inf."""
    n = len(blocks)
    lo = min(blocks) * 0.9995
    hi = min(blocks) * (1.0 - 1e-9)
    best = None
    for gi in range(200):
        c_inf = lo + (hi - lo) * gi / 199.0
        diffs = [b - c_inf for b in blocks]
        if any(d <= 0 for d in diffs):
            continue
        # log-linear: ln(d_k) = ln(A) - k/tau
        xs = list(range(1, n + 1))
        ys = [math.log(d) for d in diffs]
        xm = sum(xs) / n
        ym = sum(ys) / n
        den = sum((x - xm) ** 2 for x in xs)
        slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den
        intercept = ym - slope * xm
        tau = -1.0 / slope if slope < 0 else math.inf
        a = math.exp(intercept)
        resid = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
        if best is None or resid < best["resid"]:
            best = {"c_inf": c_inf, "a": a, "tau": tau, "resid": resid}
    if best is None:
        return {"fit": None, "reason": "no admissible C_inf grid point"}
    k99 = None
    if math.isfinite(best["tau"]) and best["a"] > 0:
        # smallest k with |A|*exp(-k/tau) <= 0.01*|c_inf|
        target = 0.01 * abs(best["c_inf"])
        if abs(best["a"]) <= target:
            k99 = 1
        else:
            k99 = math.ceil(math.log(abs(best["a"]) / target) * best["tau"])
    return {
        "fit": {
            "C_inf": best["c_inf"],
            "A": best["a"],
            "tau_ftt": best["tau"],
            "resid_logspace": best["resid"],
        },
        "k_at_1pct_of_Cinf": k99,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--armA", required=True)
    ap.add_argument("--armB", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    a = json.load(open(args.armA, encoding="utf-8"))
    b = json.load(open(args.armB, encoding="utf-8"))
    warm = a["warmup_steps"]
    ftt = a["ftt_steps"]
    ba = block_means(a["ct_series"], warm, ftt)
    bb = block_means(b["ct_series"], warm, ftt)
    fa = fit_exponential(ba)
    fb = fit_exponential(bb)
    per_block_diff = [(bb[i] - ba[i]) / abs(ba[i]) * 100.0 for i in range(len(ba))]
    asymptotic_diff = None
    if fa["fit"] and fb["fit"]:
        asymptotic_diff = (
            (fb["fit"]["C_inf"] - fa["fit"]["C_inf"]) / abs(fa["fit"]["C_inf"]) * 100.0
        )
    result = {
        "task_key": "theme-suboff-0102-1022-52",
        "lane": "X384",
        "note": "Convergence analysis of the 10-FTT runs (no new compute). The frozen protocol-4 triad is not passed at 10 FTT (both arms still relaxing from the rest initial condition); this quantifies the decay and the asymptotic difference.",
        "armA": {
            "inlet": a["inlet"],
            "block_means": ba,
            "fit": fa,
        },
        "armB": {
            "inlet": b["inlet"],
            "block_means": bb,
            "fit": fb,
        },
        "per_block_diff_pct": per_block_diff,
        "asymptotic_diff_pct": asymptotic_diff,
        "window_ftt": len(ba),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(
        json.dumps(
            {
                "armA_C_inf": fa["fit"]["C_inf"] if fa["fit"] else None,
                "armB_C_inf": fb["fit"]["C_inf"] if fb["fit"] else None,
                "asymptotic_diff_pct": asymptotic_diff,
                "per_block_diff_pct": [round(x, 3) for x in per_block_diff],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
