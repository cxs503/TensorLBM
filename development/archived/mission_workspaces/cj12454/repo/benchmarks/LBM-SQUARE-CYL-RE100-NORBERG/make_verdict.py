#!/usr/bin/env python3
"""Zero-hand-copy verdict builder for LBM-SQUARE-CYL-RE100-NORBERG.

Reads results.json (produced by run.py) + case.json (refs/tolerance) and writes
verdict.json. Every number in the verdict is injected from the run artifacts.

Usage::

    python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/make_verdict.py \
        --results runs/LBM-SQUARE-CYL-RE100-NORBERG/results.json \
        --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/case.json \
        --out benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/verdict.json \
        --mission-id 30177 --round 1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mission-id", type=int, required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--notes", default="")
    ap.add_argument(
        "--mission-tol",
        type=float,
        default=None,
        help="optional stricter mission acceptance tolerance (e.g. 0.05); adds mission_acceptance block",
    )
    args = ap.parse_args(argv)

    res = json.loads(Path(args.results).read_text())
    case = json.loads(Path(args.case).read_text())
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    tol = float(case["tolerance"]["rel_tol"])

    got_cd = res["cd"]
    got_st = res["st"]
    ref_cd = float(refs["Cd"]["value"])
    ref_st = float(refs["St"]["value"])
    err_cd = abs(got_cd - ref_cd) / ref_cd
    err_st = abs(got_st - ref_st) / ref_st if got_st is not None else None

    pass_cd = bool(err_cd <= tol)
    pass_st = bool(err_st is not None and err_st <= tol)
    verdict = "PASS" if (pass_cd and pass_st) else "FAIL"

    out = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "ref": {
            "Cd": {
                "value": ref_cd,
                "source": refs["Cd"]["source"],
                "locator": refs["Cd"]["locator"],
            },
            "St": {
                "value": ref_st,
                "source": refs["St"]["source"],
                "locator": refs["St"]["locator"],
            },
            "Cd_numerical_cluster": {
                "value": 1.488,
                "source": "Okajima 1982, JFM 132:209-227, Fig. 8 (cross-check, not scored)",
            },
        },
        "got": {
            "Cd": got_cd,
            "St": got_st,
            "St_crossing": res.get("st_crossing"),
            "Cl_amp": res.get("cl_amp"),
        },
        "rel_error": {
            "Cd": round(err_cd, 4),
            "St": round(err_st, 4) if err_st is not None else None,
        },
        "tolerance": {"rel_tol": tol, "quantity": "Cd", "st_note": "St 同取 8%（锚点惯例）"},
        "pass": {"Cd": pass_cd, "St": pass_st},
        "repro_cmd": case["suggested_command"],
        "artifacts": [
            "runs/LBM-SQUARE-CYL-RE100-NORBERG/results.json",
            "runs/LBM-SQUARE-CYL-RE100-NORBERG/series.npz",
            "runs/LBM-SQUARE-CYL-RE100-NORBERG/field.npz",
        ],
        "notes": args.notes,
    }
    if args.mission_tol is not None:
        out["mission_acceptance"] = {
            "mission_id": args.mission_id,
            "rel_tol": args.mission_tol,
            "Cd": bool(err_cd <= args.mission_tol),
            "St": bool(err_st is not None and err_st <= args.mission_tol),
            "pass": bool(
                err_cd <= args.mission_tol and err_st is not None and err_st <= args.mission_tol
            ),
        }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
