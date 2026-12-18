#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE200 — verdict generator (benchmark 专项·验证 R1).

Reads a run result JSON and writes the benchmark verdict.json in the
task-specified schema:

    {"mission_id": <MID>, "round": 1, "verdict": "PASS"|"FAIL",
     "ref": {...}, "got": {...}, "rel_error": {...}, "tolerance": {...},
     "repro_cmd": "...", "artifacts": [...], "notes": "..."}

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-RE200/gen_verdict.py \
        --result runs/sphere_drag_sn_re200_d24.json --mission 32953 --round 1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--result", required=True, help="run result JSON path")
    ap.add_argument("--mission", type=int, default=32953)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--repro-cmd", default=None, help="one-click reproduce command")
    ap.add_argument("--notes", default="", help="verdict notes")
    args = ap.parse_args()

    case = json.loads((CASE_DIR / "case.json").read_text())
    data = json.loads(open(args.result).read())
    ref = case["ref"][0]
    tol = case["tolerance"]["rel_tol"]
    cd = data.get("Cd")
    cd_ref = data.get("Cd_ref")
    finite = isinstance(cd, (int, float)) and math.isfinite(cd) and cd_ref is not None
    rel_err = (cd - cd_ref) / cd_ref if finite else None
    within = finite and abs(rel_err) <= tol
    if data.get("diverged"):
        verdict = "FAIL"
    elif not finite:
        verdict = "FAIL"
    else:
        verdict = "PASS" if within else "FAIL"

    repro_cmd = args.repro_cmd or (
        "PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE200/run.py "
        f"--D {data.get('D')} --Re 200 --steps {data.get('steps')} --device cpu "
        f"--threads 128 --ulb 0.05 --out runs/sphere_drag_sn_re200_d{data.get('D')}.json"
    )

    result = {
        "mission_id": args.mission,
        "round": args.round,
        "verdict": verdict,
        "headline": (
            f"{verdict}: LBM-SPHERE-DRAG-SN-RE200 — Cd={cd:.6f} vs "
            f"Schiller-Naumann {cd_ref:.6f} at Re={data.get('re_eff'):.0f}, "
            f"rel_err={rel_err * 100:+.2f}% (gate ±{tol * 100:.0f}%)"
            if finite
            else f"{verdict}: LBM-SPHERE-DRAG-SN-RE200 — no finite Cd"
        ),
        "ref": ref,
        "got": {
            "cd": cd if finite else None,
            "cd_std": None,
            "D": data.get("D"),
            "steps": data.get("steps"),
            "domain_lu": data.get("domain"),
            "tau": data.get("tau"),
            "u_lb": data.get("u_in"),
            "ma": data.get("ma"),
            "re_eff": data.get("re_eff"),
            "blockage_pct": data.get("blockage_pct"),
            "drift_pct": data.get("drift_pct"),
            "diverged": data.get("diverged"),
            "n_window": data.get("n_window"),
            "sim_time_s": data.get("sim_time_s"),
        },
        "rel_error": {"cd": rel_err, "cd_pct": rel_err * 100 if rel_err is not None else None},
        "tolerance": {"rel_tol": tol, "quantity": "Cd", "within": within},
        "repro_cmd": repro_cmd,
        "artifacts": [
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/case.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/run.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/make_figures.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/gen_verdict.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/figures/cd_vs_step.png",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/figures/got_vs_ref.png",
            str(args.result),
        ],
        "notes": args.notes,
    }
    (CASE_DIR / "verdict.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{verdict}: {CASE_DIR / 'verdict.json'}")
    print(
        f"  Cd={cd:.6f}  Cd_ref={cd_ref:.6f}  rel_err={rel_err * 100:+.2f}%"
        if finite
        else "  no finite Cd"
    )


if __name__ == "__main__":
    main()
