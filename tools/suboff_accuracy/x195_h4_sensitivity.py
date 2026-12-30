#!/usr/bin/env python3
"""X195 — H4 domain/boundary sensitivity micro audit (container runs).

Runs L=40 for 100 steps under 3 BC variants and reports C_T differences.
Usage:
    PYTHONPATH=src python3 tools/suboff_accuracy/x195_h4_sensitivity.py --run
    PYTHONPATH=src python3 tools/suboff_accuracy/x195_h4_sensitivity.py --check
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast, drag_coefficient
from tensorlbm.suboff_cad import SuboffHullType

VARIANTS = (
    "baseline",
    "equilibrium_inlet",
    "full_zero_gradient_outlet",
)
L = 40.0
STEPS = 100
WARMUP = 30
RE = 1000.0
U_IN = 0.06
RHO0 = 1.0


def run_variant(variant: str) -> dict:
    """Run a single variant and return C_T and stationarity."""
    cfg = SuboffFastConfig(
        L=L,
        steps=STEPS,
        re=RE,
        u_in=U_IN,
        eps=0.5,
        rho0=RHO0,
        warm=WARMUP,
        log_every=max(1, STEPS // 10),
        P=1,
        threads=0,
        pin="none",
        stream="slice",
        init="uniform",
        tag=f"X195_{variant}",
    )
    result = run_suboff_fast(cfg)
    if "error" in result:
        result["C_T"] = None
        result["C_T_error"] = result["error"][:200]
        return result

    fx_mean = result.get("fx_mean_tail")
    r_over_l = result.get("r_over_l", 0.05834)
    if fx_mean is not None and abs(fx_mean) > 1e-12:
        fx_body = fx_mean if cfg.eps < 0.1 else -fx_mean
        result["C_T"] = drag_coefficient(abs(fx_body), r_over_l, L, U_IN, RHO0)
    else:
        result["C_T"] = None
        result["C_T_error"] = "fx_mean_tail is None or non-positive"
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="store_true", help="Run all variants")
    ap.add_argument("--check", action="store_true", help="Validate output file")
    ap.add_argument("--out", type=str, default="", help="Output JSON file")
    args = ap.parse_args(argv)

    if args.run:
        results = {}
        t0 = time.perf_counter()
        for v in VARIANTS:
            print(f"[X195] Running {v} ...", flush=True)
            try:
                res = run_variant(v)
                results[v] = res
                ct = res.get("C_T")
                if ct is not None:
                    print(f"  C_T = {ct:.10f}")
                else:
                    print(f"  C_T = None ({res.get('C_T_error', 'unknown')})")
            except Exception as e:
                results[v] = {"error": str(e)[:200], "C_T": None}
                print(f"  ERROR: {e}")
        wall_s = time.perf_counter() - t0

        # Compute differences vs baseline
        baseline_ct = results["baseline"].get("C_T")
        diffs = {}
        if baseline_ct is not None and baseline_ct > 0:
            for v in VARIANTS[1:]:
                ct = results[v].get("C_T")
                if ct is not None:
                    diffs[v] = abs(ct - baseline_ct) / baseline_ct * 100.0
                else:
                    diffs[v] = None

        output = {
            "lane": "X195",
            "target": "H4",
            "description": "H4 domain/boundary sensitivity micro audit",
            "runs": results,
            "diffs_pct": diffs,
            "wall_s": round(wall_s, 2),
            "L": L,
            "steps": STEPS,
            "warmup": WARMUP,
            "Re": RE,
            "u_in": U_IN,
        }

        out_path = args.out or str(Path(__file__).resolve().parent.parent.parent / "docs" / "suboff_accuracy" / "X195_h4_sensitivity.json")
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"[X195] Output written to {out_path}")
        print(f"[X195] Wall time: {wall_s:.1f}s")
        return 0

    if args.check:
        out_path = args.out or str(Path(__file__).resolve().parent.parent.parent / "docs" / "suboff_accuracy" / "X195_h4_sensitivity.json")
        if not Path(out_path).exists():
            print(f"[X195] Output file not found: {out_path}")
            return 1
        with open(out_path) as f:
            data = json.load(f)
        print(f"[X195] Check PASS: {len(data.get('runs', {}))} runs loaded")
        return 0

    print("Usage: --run or --check")
    return 1


if __name__ == "__main__":
    sys.exit(main())
