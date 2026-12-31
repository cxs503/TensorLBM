#!/usr/bin/env python3
"""T11 Wall-model baseline comparison: L=60 soft vs hard wall C_D ratio.

Runs two L=60 SUBOFF cases (wall_model vs pure_bounceback) and compares
their C_T values.  The expected ratio is ~1.94×.

Usage:
    python tools/theme-siteadapt-1231-0757-77_t11_wall_model_baseline.py \
        --out-dir results/t11_wall_model_baseline
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

# Add tools/ to path for h2_run_case imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from suboff_accuracy.h2_run_case import main as h2_run_main


def run_case(
    run_id: str,
    out_dir: Path,
    wall_treatment: str,
    nu_floor: float,
    L: float = 60.0,
    P: int = 16,
    threads: int = 35,
    warm: int = 2000,
    steps: int = 40000,
) -> dict:
    """Run one H2 case and return the result dict."""
    cmd = [
        "--run-id", run_id,
        "--out-dir", str(out_dir / run_id),
        "--L", str(L),
        "--P", str(P),
        "--threads", str(threads),
        "--nu-floor", str(nu_floor),
        "--wall-treatment", wall_treatment,
        "--warm", str(warm),
        "--steps", str(steps),
    ]
    result = h2_run_main(cmd)
    result_path = out_dir / run_id / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    return {"status": "no_result", "run_id": run_id}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="results/t11_wall_model_baseline", help="Output directory")
    ap.add_argument("--L", type=float, default=60.0, help="Body length L")
    ap.add_argument("--P", type=int, default=16, help="Process count")
    ap.add_argument("--threads", type=int, default=35, help="Threads per process")
    ap.add_argument("--warm", type=int, default=2000, help="Warmup steps")
    ap.add_argument("--steps", type=int, default=40000, help="Total steps")
    ap.add_argument("--nu-floor", type=float, default=0.001, help="Nu floor for wall_model")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run wall_model case
    print("Running wall_model case...")
    wm_result = run_case(
        "t11_wall_model",
        out_dir,
        wall_treatment="wall_model",
        nu_floor=args.nu_floor,
        L=args.L,
        P=args.P,
        threads=args.threads,
        warm=args.warm,
        steps=args.steps,
    )
    print(f"wall_model status: {wm_result.get('status')}")

    # Run pure_bounceback case
    print("Running pure_bounceback case...")
    pb_result = run_case(
        "t11_pure_bounceback",
        out_dir,
        wall_treatment="pure_bounceback",
        nu_floor=args.nu_floor,
        L=args.L,
        P=args.P,
        threads=args.threads,
        warm=args.warm,
        steps=args.steps,
    )
    print(f"pure_bounceback status: {pb_result.get('status')}")

    # Compare results
    wm_ct = wm_result.get("C_T")
    pb_ct = pb_result.get("C_T")

    if wm_ct is None or pb_ct is None:
        print("ERROR: Could not compute C_T for one or both cases.")
        return 1

    ratio = wm_ct / pb_ct if pb_ct != 0 else float("inf")

    comparison = {
        "wall_model_C_T": wm_ct,
        "pure_bounceback_C_T": pb_ct,
        "ratio_wm_pb": ratio,
        "expected_ratio_range": [1.8, 2.1],
        "status": "ok" if 1.8 <= ratio <= 2.1 else "ratio_out_of_range",
    }

    result_path = out_dir / "comparison.json"
    result_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(f"Comparison written to {result_path}")
    print(json.dumps(comparison, indent=2))

    return 0 if comparison["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
