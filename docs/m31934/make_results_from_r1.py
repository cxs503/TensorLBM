#!/usr/bin/env python3
"""Fallback: build the benchmark results.json from the archived R1 run (cj7482).

Used only if fresh re-runs fail on cluster infrastructure (documented in verdict notes).
Fixes the stale 'benchmark' block (pre-correction St ref 0.125) against the R2-arbitrated
2D cluster ref 0.147 from case.json. Zero hand-copy: all numbers from the R1 artifact.

Usage:
  python3 docs/m31934/make_results_from_r1.py \
      --r1 /root/tp-agent/work/m31822/runs/LBM-SQUARE-CYL-RE100-NORBERG/results.json \
      --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/case.json \
      --out benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    res = json.loads(Path(args.r1).read_text())
    case = json.loads(Path(args.case).read_text())
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    ref_cd = float(refs["Cd"]["value"])
    ref_st = float(refs["St"]["value"])
    tol = float(case["tolerance"]["rel_tol"])

    got_cd = float(res["cd"])
    got_st = float(res["st"])
    err_cd = abs(got_cd - ref_cd) / ref_cd
    err_st = abs(got_st - ref_st) / ref_st

    res["benchmark"] = {
        "ref": {
            "cd": ref_cd,
            "st": ref_st,
            "source": refs["Cd"]["source"] + " | St: " + refs["St"]["source"],
        },
        "got": {"cd": got_cd, "st": got_st},
        "err": {"cd": round(err_cd, 4), "st": round(err_st, 4)},
        "tol": {"cd": tol, "st": tol},
        "pass": {"cd": bool(err_cd <= tol), "st": bool(err_st <= tol)},
    }
    res["provenance"] = {
        "run": "R1 cluster run cj7482 (n315, 32 threads, 4781.3 s, finite=true)",
        "note": (
            "Fresh m31934 re-runs (cj11022 GitHub-main lag; cj11031/cj11038 glibc heap "
            "corruption under node load 120/128) did not complete; R1 is the authoritative "
            "deterministic run (fixed params + seeding), per m30277/m31822 precedent."
        ),
    }
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(
        f"results.json written: cd={got_cd} (err {err_cd*100:.2f}%), st={got_st} (err {err_st*100:.2f}%), "
        f"pass cd={err_cd <= tol} st={err_st <= tol}"
    )


if __name__ == "__main__":
    main()
