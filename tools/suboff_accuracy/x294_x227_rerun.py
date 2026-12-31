#!/usr/bin/env python3
"""X294: verification-debt re-run of the X227 exact micro-config on current main,
plus a root-cause probe of the X227 p-sign (the open item flagged by X288).

What it does
------------
1. Re-runs X227's exact micro-config (L=20/30/40, steps=50, warmup=10, D3Q19 BGK
   tau=0.58, u_in=0.06, fp32, momentum-exchange C_T) by importing the committed
   ``x227_stair_estimation.run_micro_case`` (guarantees the identical solver loop),
   and compares each C_T against the committed ``docs/suboff_accuracy/X227_results.json``.
2. Re-derives the committed power-law fit and shows it is reproducible ONLY when the
   fit is run on |C_T| (absolute values), because the stored C_T values are negative.
3. Shows the committed tool's own ``fit_power_law`` degenerates (p=-0.0, a=1.0) on the
   stored negative C_T values (it filters ``y > 0`` -> empty), so the committed ``fit``
   field is NOT reproducible by re-running the committed tool as-is.

Root-cause conclusion (see docs/suboff_accuracy/X294_x227_rerun.md)
--------------------------------------------------------------------
X227's "p=+0.67" (the p>0 family cited by X288) is an artifact of (a) a sign
convention (momentum-exchange force on the fluid, hence negative) and (b) a fit that
was evidently run on |C_T|. It is not an independent physical counter-example to the
p<0 family (X174/X271). The C_T magnitudes are also far outside the physical band
(X227 itself flags this), so no H5 accuracy claim is made here.

No remote jobs, no GPU. Container micro-runs only (L<=40, <=50 steps per arm).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from x227_stair_estimation import run_micro_case, fit_power_law  # noqa: E402

COMMITTED = _REPO_ROOT / "docs" / "suboff_accuracy" / "X227_results.json"
LENGTHS = [20, 30, 40]
STEPS = 50
WARMUP = 10


def fit_abs_power_law(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Fit |y| = a * x^(-p) by log-log OLS (the transform that reproduces X227's fit)."""
    lx = [math.log(x) for x in xs if x > 0]
    ly = [math.log(abs(y)) for y in ys if abs(y) > 0]
    n = len(lx)
    if n < 2 or n != len(ly):
        return (float("nan"), float("nan"))
    sx = sum(lx)
    sy = sum(ly)
    sxy = sum(a * b for a, b in zip(lx, ly))
    sx2 = sum(a * a for a in lx)
    denom = n * sx2 - sx * sx
    if abs(denom) < 1e-12:
        return (float("nan"), float("nan"))
    p = -(n * sxy - sx * sy) / denom
    a = math.exp((sy + p * sx) / n)
    return (a, p)


def rel_diff(x: float, y: float) -> float:
    if y == 0:
        return 0.0 if x == 0 else float("inf")
    return abs(x - y) / abs(y)


def analyze(rerun: dict, committed: dict) -> dict:
    """Pure-arithmetic analysis of a re-run vs the committed X227 record (no solver)."""
    committed_runs = {r["length_lu"]: r for r in committed["runs"]}
    per_arm = []
    max_rel = 0.0
    for r in rerun["runs"]:
        L = r["length_lu"]
        c = committed_runs[L]["C_T"]
        rd = rel_diff(r["C_T"], c)
        max_rel = max(max_rel, rd)
        per_arm.append({
            "length_lu": L,
            "rerun_C_T": r["C_T"],
            "committed_C_T": c,
            "rel_diff": rd,
            "bitwise_equal": r["C_T"] == c,
        })
    xs = [r["length_lu"] for r in rerun["runs"]]
    ys = [r["C_T"] for r in rerun["runs"]]
    a_abs, p_abs = fit_abs_power_law(xs, ys)
    a_deg, p_deg = fit_power_law(xs, ys)  # committed tool's own fitter on stored (negative) C_T
    committed_fit = committed["fit"]
    return {
        "lane": "X294",
        "target": "X227",
        "config": {"lengths": LENGTHS, "steps": STEPS, "warmup": WARMUP,
                   "collision": "D3Q19 BGK", "tau": 0.58, "u_in": 0.06, "dtype": "float32",
                   "ct_method": "momentum-exchange (force on fluid)"},
        "per_arm": per_arm,
        "max_rel_diff": max_rel,
        "all_bitwise_equal": all(p["bitwise_equal"] for p in per_arm),
        "reproducible": max_rel <= 1e-6,
        "fit_on_abs_CT": {"a": a_abs, "p": p_abs},
        "fit_on_stored_CT_committed_fitter": {"a": a_deg, "p": p_deg},
        "committed_fit": committed_fit,
        "abs_fit_matches_committed": (
            abs(a_abs - committed_fit["a"]) <= 1e-6 * abs(committed_fit["a"])
            and abs(p_abs - committed_fit["p"]) <= 1e-6
        ),
        "committed_fitter_degenerate_on_negative_CT": (abs(p_deg) < 1e-12 and abs(a_deg - 1.0) < 1e-12),
        "note": (
            "C_T values reproduce; the committed fit is reproducible only on |C_T| "
            "because stored C_T are negative (momentum-exchange sign convention). "
            "No H5 accuracy claim: C_T magnitudes are far outside the physical band."
        ),
    }


def main() -> int:
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    runs = []
    for L in LENGTHS:
        print(f"Running L={L} (steps={STEPS}, warmup={WARMUP}) ...", flush=True)
        res = run_micro_case(L, STEPS, WARMUP, device="cpu")
        runs.append(res)
        print(f"  C_T={res['C_T']}", flush=True)
    rerun = {"runs": runs}
    out = analyze(rerun, committed)
    out_path = _REPO_ROOT / "docs" / "suboff_accuracy" / "X294_x227_rerun.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "max_rel_diff": out["max_rel_diff"],
        "all_bitwise_equal": out["all_bitwise_equal"],
        "reproducible": out["reproducible"],
        "fit_on_abs_CT": out["fit_on_abs_CT"],
        "committed_fit": out["committed_fit"],
        "abs_fit_matches_committed": out["abs_fit_matches_committed"],
        "committed_fitter_degenerate": out["committed_fitter_degenerate_on_negative_CT"],
    }, indent=2))
    print(f"saved -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
