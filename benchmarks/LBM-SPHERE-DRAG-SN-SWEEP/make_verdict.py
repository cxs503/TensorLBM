#!/usr/bin/env python3
"""Generate verdict.json for LBM-SPHERE-DRAG-SN-SWEEP from run artifacts.

Zero hand-copy: every number in verdict.json is read from the run JSONs
(runs/sn_sweep_re*.json) or recomputed from the closed-form reference.

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/make_verdict.py \
        --runs runs/sn_sweep_re10.json runs/sn_sweep_re50.json \
              runs/sn_sweep_re100.json runs/sn_sweep_re200.json \
              runs/sn_sweep_re400.json \
        --out benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/verdict.json
"""

from __future__ import annotations

import argparse
import json
import math
import os

RE_ORDER = [10, 50, 100, 200, 400]
REL_TOL = 0.08


def cd_ref(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mission-id", type=int, default=35084)
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()

    by_re: dict[int, dict] = {}
    for path in args.runs:
        with open(path) as fh:
            d = json.load(fh)
        m = d["meta"]
        by_re[int(m["re"])] = (path, m)

    ref_block, got_block, err_block = {}, {}, {}
    all_pass = True
    notes = []
    for re in RE_ORDER:
        if re not in by_re:
            got_block[f"Re{re}"] = {"status": "MISSING_RUN"}
            err_block[f"Re{re}"] = None
            all_pass = False
            notes.append(f"Re={re}: run artifact missing")
            continue
        path, m = by_re[re]
        ref = cd_ref(re)
        ref_block[f"Re{re}"] = {
            "quantity": "Cd",
            "unit": "dimensionless",
            "value": round(ref, 6),
            "source": "Schiller & Naumann (1933) Chemie-Ing.-Tech. 5:318 Eq.(1): "
                      "Cd=24/Re*(1+0.15*Re^0.687); cross: Clift, Grace & Weber (1978) Fig.2.4",
        }
        cd_wet = m.get("cd_wet_node_window")
        cd_pf = m.get("cd_pressure_friction_window")
        err_wet = m.get("err_wet_node_pct")
        err_pf = m.get("err_pressure_friction_pct")
        got_block[f"Re{re}"] = {
            "Cd_wet_node": None if cd_wet is None else round(cd_wet, 6),
            "Cd_pressure_friction": None if cd_pf is None else round(cd_pf, 6),
            "re_eff": round(m["re_eff"], 4),
            "tau": round(m["tau"], 5),
            "steps": m["steps"],
            "diverged": m["diverged"],
            "domain_lu": m["domain_lu"],
            "n_samples": m["n_samples"],
            "source": os.path.relpath(path),
        }
        if m["diverged"]:
            err_block[f"Re{re}"] = None
            all_pass = False
            notes.append(f"Re={re}: DIVERGED at step {m['steps']}")
            continue
        if cd_wet is None or err_wet is None:
            err_block[f"Re{re}"] = None
            all_pass = False
            notes.append(f"Re={re}: no finite wet-node window mean")
            continue
        err_block[f"Re{re}"] = round(abs(err_wet) / 100.0, 6)
        if abs(err_wet) / 100.0 > REL_TOL:
            all_pass = False
            notes.append(
                f"Re={re}: wet-node |err|={abs(err_wet):.2f}% > 8% "
                f"(pressure+friction cross-check: {err_pf:+.2f}%)"
            )

    verdict = "PASS" if all_pass else "FAIL"
    headline = (
        "PASS: all five Re arms within 8% of Schiller-Naumann (wet-node MEM primary)"
        if all_pass
        else "FAIL: see notes for the out-of-tolerance / diverged arms"
    )

    out = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "headline": headline,
        "ref": ref_block,
        "got": got_block,
        "rel_error": err_block,
        "tolerance": {"rel_tol": REL_TOL, "quantity": "Cd (each Re point)"},
        "repro_cmd": " && ".join(
            f"PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py "
            f"--re {re} --out runs/sn_sweep_re{re}.json"
            for re in RE_ORDER
        ),
        "artifacts": [
            "benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/case.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/verdict.json",
        ] + [os.path.relpath(p) for p in args.runs],
        "notes": "; ".join(notes) if notes else "all arms within tolerance",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"written {args.out}: {verdict}")
    print(json.dumps({"verdict": verdict, "rel_error": err_block}, indent=2))


if __name__ == "__main__":
    main()
