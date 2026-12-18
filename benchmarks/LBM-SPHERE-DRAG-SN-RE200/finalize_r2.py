#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE200 — round-2 verdict + figure finaliser (mission 33017).

Reads the fresh run result JSON(s) (D=24 judged arm, D=16 resolution-ladder
arm) and writes:
  * verdict.json (mission_id=33017, round 2, schema identical to R1)
  * figures/cd_vs_step.png, figures/got_vs_ref.png (+ wake contour if a field
    snapshot is supplied)

All numbers in verdict.json come from the run result JSONs (no hand copying).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True, help="judged-arm result JSON (D=24)")
    ap.add_argument("--ladder", nargs="*", default=[], help="extra resolution-arm JSONs")
    ap.add_argument("--mission", type=int, default=33017)
    ap.add_argument("--round", type=int, default=2)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    case = json.loads((CASE_DIR / "case.json").read_text())
    ref = case["ref"][0]
    tol = case["tolerance"]["rel_tol"]

    prim = json.loads(Path(args.primary).read_text())
    cd = prim["Cd"]
    cd_ref = prim["Cd_ref"]
    rel = (cd - cd_ref) / cd_ref
    within = abs(rel) <= tol
    verdict = "PASS" if (within and not prim.get("diverged")) else "FAIL"

    arms = {}
    for p in [args.primary] + list(args.ladder):
        d = json.loads(Path(p).read_text())
        arms[f"D{d['D']}_{d['steps']}"] = {
            "job_source": d.get("job_id"),
            "D": d["D"],
            "steps": d["steps"],
            "domain_lu": d["domain"],
            "tau": d["tau"],
            "u_lb": d["u_in"],
            "ma": d["ma"],
            "re_eff": d["re_eff"],
            "blockage_pct": d["blockage_pct"],
            "Cd": d["Cd"],
            "Cd_prev_window": d.get("Cd_prev_window"),
            "drift_pct": d.get("drift_pct"),
            "rel_error_pct": d["rel_error"] * 100.0,
            "diverged": d["diverged"],
            "sim_time_s": d.get("sim_time_s"),
        }

    repro = (
        "mkdir -p runs && PYTHONPATH=src python3 "
        "benchmarks/LBM-SPHERE-DRAG-SN-RE200/run.py "
        f"--D {prim['D']} --Re 200 --steps {prim['steps']} --device cpu "
        f"--threads 64 --ulb 0.05 --out runs/sphere_drag_sn_re200_d{prim['D']}_r2.json"
    )

    result = {
        "mission_id": args.mission,
        "round": args.round,
        "verdict": verdict,
        "headline": (
            f"{verdict}: LBM-SPHERE-DRAG-SN-RE200 — Cd={cd:.6f} at D={prim['D']} "
            f"vs Schiller-Naumann {cd_ref:.6f}, rel_err={rel * 100:+.2f}% "
            f"(gate ±{tol * 100:.0f}%)"
        ),
        "ref": ref,
        "got": {
            "cd": cd,
            "cd_std": None,
            "D": prim["D"],
            "steps": prim["steps"],
            "domain_lu": prim["domain"],
            "tau": prim["tau"],
            "u_lb": prim["u_in"],
            "ma": prim["ma"],
            "re_eff": prim["re_eff"],
            "blockage_pct": prim["blockage_pct"],
            "drift_pct": prim["drift_pct"],
            "diverged": prim["diverged"],
            "n_window": prim["n_window"],
            "sim_time_s": prim["sim_time_s"],
        },
        "rel_error": {"cd": rel, "cd_pct": rel * 100.0},
        "tolerance": {"rel_tol": tol, "quantity": "Cd", "within": within},
        "repro_cmd": repro,
        "arms": arms,
        "artifacts": [
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/case.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/run.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/diag_variants.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/finalize_r2.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/make_figures.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/gen_verdict.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/evidence/variant_ablation_r2.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/evidence/geometry_mask_mismatch_r2.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/figures/cd_vs_step.png",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE200/figures/got_vs_ref.png",
            "tests/test_lbm_sphere_drag_sn_re200.py",
            str(args.primary),
        ],
        "notes": args.notes,
    }
    (CASE_DIR / "verdict.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(verdict, f"Cd={cd:.6f} rel={rel * 100:+.2f}%")
    for k, v in arms.items():
        print(k, v["Cd"], v["rel_error_pct"], v["drift_pct"])


if __name__ == "__main__":
    main()
