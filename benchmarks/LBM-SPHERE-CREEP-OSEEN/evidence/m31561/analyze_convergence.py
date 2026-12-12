#!/usr/bin/env python3
"""LBM-SPHERE-CREEP-OSEEN T1 rework2 — grid-convergence scan analysis.

Reads the per-grid ``results.json`` files produced by
``benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py`` (zero-hand-copy: every number in
the final artifact is read from those files), fits the grid-convergence order,
and writes ``runs/LBM-SPHERE-CREEP-OSEEN-convergence/postprocess/results.json``.

Convergence model:  Cd(D) = Cd_inf + C * D^(-p)
  -> log(Cd - Cd_inf) = log C - p log D
With 3 grids we fit (p, Cd_inf, C) by least squares on the two successive
differences (Richardson-style), and also report the simple two-grid order
  p_ij = log(Cd_i - Cd_j) / log(D_j / D_i)   (assuming Cd_inf << Cd_j - Cd_i)
and the three-grid Richardson order
  p = log( (Cd_coarse - Cd_mid) / (Cd_mid - Cd_fine) ) / log(r)
with refinement ratio r = D_mid/D_fine = D_coarse/D_mid.

Scoring (task T1 rework2):
  1. >= 3 grids converged (window stability < 1 %, drift < 1 %)
  2. Stokes / Oseen benchmark errors all reported; <= 15 % pass, else honest FAIL
  3. convergence order >= 1.8
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
RUN_ROOT = REPO_ROOT / "runs" / "LBM-SPHERE-CREEP-OSEEN-convergence"


def oseen_cd(re: float) -> float:
    return 24.0 / re * (1.0 + 3.0 * re / 8.0)


def stokes_cd(re: float) -> float:
    return 24.0 / re


def load_grid(out_root: Path, re: float, d: int) -> dict:
    p = out_root / f"re{re:g}_d{d}" / "results.json"
    if not p.exists():
        # run.py writes one results.json per case dir; fall back to scanning
        for cand in sorted(out_root.glob(f"re{re:g}_d{d}/*.json")):
            if cand.name == "results.json":
                p = cand
                break
    if not p.exists():
        raise FileNotFoundError(p)
    with open(p) as f:
        return json.load(f)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--output-dir", type=Path, default=RUN_ROOT / "postprocess")
    ap.add_argument("--Re", default="0.1")
    ap.add_argument("--D", default="8,16,32")
    ap.add_argument("--job", default="cj10379")
    args = ap.parse_args()

    out_root = args.out_root
    res = [float(x) for x in args.Re.split(",")]
    ds = [int(x) for x in args.D.split(",")]
    assert len(ds) >= 3, "need >= 3 grids"

    grids = []
    for re in res:
        for d in ds:
            rec = load_grid(out_root, re, d)
            grids.append(rec)

    # Group by Re
    by_re: dict[float, list[dict]] = {}
    for rec in grids:
        by_re.setdefault(rec["Re"], []).append(rec)

    report = {
        "task": "T1 rework2 — Re=0.01-1.0 creeping-flow sphere drag grid-convergence scan",
        "mission_id": 31561,
        "job_id": args.job,
        "anchor": "BENCH-LBM-SPHERE-CREEP-OSEEN",
        "reference": {
            "stokes": "Cd = 24/Re (exact, Re -> 0)",
            "oseen": "Cd = (24/Re)(1 + 3Re/8) (Oseen 1913 first-order inertial correction)",
        },
        "per_re": {},
        "verdict": {},
    }

    all_pass = True
    for re, recs in sorted(by_re.items()):
        recs.sort(key=lambda r: r["D_cells"])
        ds_ = [r["D_cells"] for r in recs]
        cds = [r["got"]["Cd_MEM_window_mean"] for r in recs]
        stabs = [r["got"]["Cd_MEM_window_stability_pct"] for r in recs]
        drifts = [r["got"]["Cd_MEM_window_drift_pct"] for r in recs]

        # Convergence: Richardson order from 3 grids
        d_co, d_mid, d_fi = ds_[0], ds_[1], ds_[2]
        cd_co, cd_mid, cd_fi = cds[0], cds[1], cds[2]
        r_ratio = d_mid / d_fi  # = d_co/d_mid for geometric sequence
        # Richardson: p = log((cd_co - cd_mid)/(cd_mid - cd_fi)) / log(r)
        num = (cd_co - cd_mid) / (cd_mid - cd_fi)
        if num > 0:
            p_rich = math.log(num) / math.log(r_ratio)
        else:
            p_rich = float("nan")
        # Two-grid orders (assume Cd_inf = 0, i.e. error ~ C/D^p with Cd_inf negligible)
        p_12 = (
            math.log(abs(cd_co - cd_mid)) / math.log(d_mid / d_co)
            if cd_co != cd_mid
            else float("nan")
        )
        p_23 = (
            math.log(abs(cd_mid - cd_fi)) / math.log(d_fi / d_mid)
            if cd_mid != cd_fi
            else float("nan")
        )

        # Extrapolated (infinite-grid) Cd via Richardson
        if (cd_mid - cd_fi) != 0:
            cd_inf = (
                (cd_fi * (r_ratio**p_rich) - cd_mid) / (r_ratio**p_rich - 1.0)
                if p_rich == p_rich
                else cd_fi
            )
        else:
            cd_inf = cd_fi

        stokes = stokes_cd(re)
        oseen = oseen_cd(re)

        arms = []
        for r, d, cd, st, dr in zip(recs, ds_, cds, stabs, drifts):
            err_st = (cd - stokes) / stokes
            err_os = (cd - oseen) / oseen
            arms.append(
                {
                    "D_cells": d,
                    "Cd": cd,
                    "domain_lu": r["domain_lu"],
                    "total_cells": r["total_cells"],
                    "tau": r["tau"],
                    "u_lb": r["u_lb"],
                    "nu_lb": r["nu_lb"],
                    "steps_done": r["steps_done"],
                    "window_stability_pct": st,
                    "window_drift_pct": dr,
                    "err_vs_Stokes_pct": err_st * 100.0,
                    "err_vs_Oseen_pct": err_os * 100.0,
                    "pass_stokes_15pct": abs(err_st) <= 0.15,
                    "pass_oseen_15pct": abs(err_os) <= 0.15,
                    "output_dir": r["output_dir"],
                }
            )

        # Criteria
        c1_converged = all(s < 1.0 for s in stabs) and all(
            (d_ < 1.0) if d_ == d_ else False for d_ in drifts
        )
        c2_stokes = all(a["pass_stokes_15pct"] for a in arms)
        c2_oseen = all(a["pass_oseen_15pct"] for a in arms)
        c3_order = (p_rich >= 1.8) if p_rich == p_rich else False

        re_verdict = {
            "Re": re,
            "grids": ds_,
            "Cd": cds,
            "ref_Stokes": stokes,
            "ref_Oseen": oseen,
            "ref_SchillerNaumann": 24.0 / re * (1.0 + 0.15 * re**0.687),
            "convergence": {
                "refinement_ratio": r_ratio,
                "order_richardson": p_rich,
                "order_two_grid_coarse_mid": p_12,
                "order_two_grid_mid_fine": p_23,
                "Cd_extrapolated": cd_inf,
            },
            "criteria": {
                "c1_ge3_grids_converged": c1_converged,
                "c2_stokes_err_le_15pct": c2_stokes,
                "c2_oseen_err_le_15pct": c2_oseen,
                "c3_order_ge_1p8": c3_order,
            },
            "arms": arms,
        }
        re_pass = c1_converged and c2_stokes and c2_oseen and c3_order
        re_verdict["pass"] = re_pass
        report["per_re"][f"Re{re:g}"] = re_verdict
        all_pass = all_pass and re_pass

    report["verdict"] = {
        "pass": all_pass,
        "criteria": {
            "c1": ">=3 grids, window stability < 1 % and drift < 1 %",
            "c2": "all arms |Cd - ref|/ref <= 15 % vs Stokes and vs Oseen",
            "c3": "Richardson convergence order >= 1.8",
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {out_path}")
    print(json.dumps(report["verdict"], indent=2))
    for k, v in report["per_re"].items():
        print(
            k,
            "pass" if v["pass"] else "FAIL",
            "order=",
            round(v["convergence"]["order_richardson"], 3)
            if v["convergence"]["order_richardson"] == v["convergence"]["order_richardson"]
            else "nan",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
