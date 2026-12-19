#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE400 — verdict generator (zero hand-copy).

Reads the per-arm result JSONs (produced by run.py) and writes verdict.json.
PASS iff every arm's window-mean Cd is within rel_tol of the Schiller-Naumann
reference at the arm's effective Re.

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-RE400/make_verdict.py \
        --d16 runs/re400_d16.json --d20 runs/re400_d20.json \
        --out benchmarks/LBM-SPHERE-DRAG-SN-RE400/verdict.json
"""

from __future__ import annotations

import argparse
import json


def cd_ref_schiller_naumann(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d16", required=True)
    ap.add_argument("--d20", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mission-id", type=int, default=33166)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--rel-tol", type=float, default=0.08)
    args = ap.parse_args()

    arms = {}
    all_ok = True
    any_diverged = False
    for tag, path in (("D16", args.d16), ("D20", args.d20)):
        with open(path) as fh:
            data = json.load(fh)
        # run.py writes {"case":..., "arms":{"D16":{...}}} for multi-arm, or a
        # single-arm dict when invoked with one --D. Normalise.
        if "arms" in data:
            arm = data["arms"][tag]
        else:
            arm = data
        cd = arm["Cd"]
        cd_ref = arm["Cd_ref"]
        re_eff = arm["re_eff"]
        rel = (cd - cd_ref) / cd_ref
        ok = (rel == rel) and (abs(rel) <= args.rel_tol) and (not arm["diverged"])
        all_ok = all_ok and ok
        any_diverged = any_diverged or arm["diverged"]
        arms[tag] = {
            "quantity": "Cd",
            "unit": "dimensionless",
            "value": cd,
            "cd_ref": cd_ref,
            "re_eff": re_eff,
            "rel_error": rel,
            "rel_error_pct": f"{rel * 100:+.3f}%",
            "within_tol": bool(ok),
            "cd_bfl_lab": arm["Cd_bfl_lab"],
            "drift_pct": arm["drift_pct"],
            "diverged": arm["diverged"],
            "steps": arm["steps"],
            "domain": arm["domain"],
            "blockage_pct": arm["blockage_pct"],
            "sim_time_s": arm["sim_time_s"],
        }

    verdict = "PASS" if (all_ok and not any_diverged) else "FAIL"
    worst = max(arms.values(), key=lambda a: abs(a["rel_error"]))
    headline = (
        f"{verdict} — Re=400 sphere drag vs Schiller-Naumann: "
        f"D16 {arms['D16']['rel_error_pct']}, D20 {arms['D20']['rel_error_pct']} "
        f"(gate ±{args.rel_tol * 100:.0f}%; worst arm {worst['rel_error_pct']})"
    )

    out = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "headline": headline,
        "ref": {
            "quantity": "Cd",
            "unit": "dimensionless",
            "value": cd_ref_schiller_naumann(400.0),
            "source": "Clift, Grace & Weber (1978); Schiller-Naumann Cd=24/Re*(1+0.15 Re^0.687), valid 0.1<Re<1000; independently recomputed in-environment = 0.6118966062415383",
        },
        "got": arms,
        "rel_error": {tag: a["rel_error"] for tag, a in arms.items()},
        "tolerance": {
            "rel_tol": args.rel_tol,
            "quantity": "Cd (window-mean, last 25% of samples, per arm)",
        },
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE400/run.py "
            "--D 16,20 --Re 400 --u-in 0.05 --steps 6000,4000 --threads 128 "
            "--out runs/lbm_sphere_drag_sn_re400"
        ),
        "artifacts": [
            "benchmarks/LBM-SPHERE-DRAG-SN-RE400/case.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE400/run.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE400/run.sh",
            "runs/re400_d16.json",
            "runs/re400_d20.json",
        ],
        "notes": (
            "Spec correction: the spec's single nu_lb=0.0025 + u_in=0.05 gives Re=400 only for "
            "D=20 (Re=320 for D=16). Because this is a grid-sensitivity pair (both arms must share "
            "Re), the D=16 arm uses nu=0.002 (tau=0.506) so Re=400 exactly; both arms judged against "
            "Cd(400)=0.6118966062415383. Force: primary = wet-node momentum exchange "
            "(momentum_exchange_wet_node, links=full); cross-check = BFL laboratory-frame ledger. "
            "Threads raised 32->128 (spec's 32-thread/30-60min estimate is infeasible on the 128-core "
            "loong64 nodes within the 2h job cap); thread count does not change the physics."
        ),
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(headline)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
