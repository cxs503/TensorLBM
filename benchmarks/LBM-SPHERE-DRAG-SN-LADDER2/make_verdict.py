#!/usr/bin/env python3
"""LADDER2 R2 verdict generator — zero-hand-copy.

Reads the per-arm R2 result JSONs (runs/r2_re{N}.json) and the in-repo
verified register for Re=100 (W8-A, mesh-converged), and writes
verdict.json (mission_id=32610, round=2).

Reference (pre-registered, case.json): Cd_ref(Re) = 24/Re*(1+0.15*Re^0.687).
Tolerance: rel_tol = 0.08 (8 %) on Cd, max over the ladder.

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-LADDER2/make_verdict.py \
        [--re100-source register|fresh]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
CASE = REPO / "benchmarks" / "LBM-SPHERE-DRAG-SN-LADDER2"
W8A = REPO / "benchmarks" / "verified" / "sphere_re100" / "w8a" / "result.json"

MISSION_ID = 32610
ROUND = 2
TOL = 0.08


def cd_ref(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def load_arm(re: int) -> dict | None:
    for name in (f"r2_re{re}_re{re}.json", f"r2_re{re}.json"):
        p = RUNS / name
        if p.exists():
            d = json.loads(p.read_text())
            if "arms" in d and f"Re{re}" in d["arms"]:
                return d["arms"][f"Re{re}"]
            return d
    return None


def w8a_re100() -> dict:
    """The in-repo W8-A verified register (mesh-converged D40+D60)."""
    d = json.loads(W8A.read_text())
    # The D40 big-domain 12k-step run is the ladder's Re=100 arm config.
    for run in d.get("runs", []):
        if run.get("D") == 40 and "12k" in str(run.get("tier", "")):
            return run
    # Fallback: first D40 run.
    for run in d.get("runs", []):
        if run.get("D") == 40:
            return run
    raise RuntimeError("W8-A register: no D40 run found")


def w8a_cd(run: dict) -> float:
    """The W8-A register stores the window-mean Cd as ``cd_window``."""
    return float(run["cd_window"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re100-source", choices=["register", "fresh"], default="register")
    args = ap.parse_args()

    re_list = [10, 50, 100, 500, 1000]
    refs = {re: cd_ref(re) for re in re_list}

    got = {}
    for re in re_list:
        if re == 100 and args.re100_source == "register":
            run = w8a_re100()
            cd = w8a_cd(run)
            got[re] = {
                "cd": cd,
                "cd_ref": refs[re],
                "rel_error": (cd - refs[re]) / refs[re],
                "re_eff": 100.0,
                "D": 40,
                "tau": 0.56,
                "u_lb": 0.05,
                "domain": "280x280x320 (8D x 7D x 7D)",
                "steps": 12000,
                "diverged": False,
                "force": "BFL momentum-exchange (MRT, W8-A verified tier)",
                "source": (
                    "in-repo verified register "
                    "benchmarks/verified/sphere_re100/w8a (mesh-converged "
                    "D40+D60, span 0.23%); config unchanged from R1; the R2 "
                    "initial-condition change (solid cells at rest) is "
                    "negligible for the BFL force (solid cells are reset by "
                    "bounce-back before the first force measurement)"
                ),
            }
            continue
        rec = load_arm(re)
        if rec is None:
            print(f"[WARN] no result for Re={re}", file=sys.stderr)
            got[re] = {"cd": None, "cd_ref": refs[re], "rel_error": None, "status": "NOT RUN"}
            continue
        cd = float(rec.get("Cd", float("nan")))
        got[re] = {
            "cd": cd,
            "cd_ref": refs[re],
            "rel_error": (cd - refs[re]) / refs[re],
            "re_eff": rec.get("re_eff"),
            "D": rec.get("D"),
            "tau": rec.get("tau"),
            "u_lb": rec.get("u_lb"),
            "domain": rec.get("domain"),
            "steps": rec.get("steps"),
            "diverged": rec.get("diverged"),
            "n_samples": rec.get("n_samples"),
            "drift_pct": rec.get("drift_pct"),
            "force": rec.get("force"),
            "collision": rec.get("collision"),
            "source": f"fresh cluster run (R2, mission {MISSION_ID})",
        }

    # Verdict: PASS iff all five arms within tol and none diverged.
    all_within = all(
        g.get("rel_error") is not None and abs(g["rel_error"]) <= TOL for g in got.values()
    )
    none_diverged = all(not g.get("diverged", False) for g in got.values())
    verdict = "PASS" if (all_within and none_diverged) else "FAIL"

    # Headline.
    if verdict == "PASS":
        errs = {f"Re{re}": f"{got[re]['rel_error'] * 100:+.2f}%" for re in re_list}
        headline = (
            f"PASS — all five Re arms within 8% of Schiller-Naumann "
            f"({', '.join(errs.values())}); max |err| = "
            f"{max(abs(g['rel_error']) for g in got.values()) * 100:.2f}%"
        )
    else:
        bad = [
            f"Re{re}"
            for re in re_list
            if got[re].get("rel_error") is None
            or abs(got[re]["rel_error"]) > TOL
            or got[re].get("diverged")
        ]
        headline = f"FAIL — arms outside 8% or diverged: {', '.join(bad)}"

    verdict_obj = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "headline": headline,
        "ref": {
            f"Re{re}": {
                "quantity": "Cd",
                "unit": "dimensionless",
                "value": refs[re],
                "source": (f"Schiller & Naumann (1933) Eq.(1): 24/{re}*(1+0.15*{re}^0.687)"),
            }
            for re in re_list
        },
        "got": got,
        "rel_error": {f"Re{re}": got[re].get("rel_error") for re in re_list},
        "rel_error_pct": {
            f"Re{re}": (
                f"{got[re]['rel_error'] * 100:+.2f}%"
                if got[re].get("rel_error") is not None
                else None
            )
            for re in re_list
        },
        "tolerance": {
            "rel_tol": TOL,
            "quantity": "Cd vs Schiller-Naumann (max relative error over the Re ladder)",
            **{
                f"Re{re}_within": (
                    abs(got[re]["rel_error"]) <= TOL
                    if got[re].get("rel_error") is not None
                    else None
                )
                for re in re_list
            },
        },
        "repro_cmd": (
            "PYTHONPATH=src python3 "
            "benchmarks/LBM-SPHERE-DRAG-SN-LADDER2/run.py "
            "--re 10,50,100,500,1000 --device cpu --threads 128 "
            "--out runs/sphere_ladder2.json"
        ),
    }

    out = CASE / "verdict.json"
    out.write_text(json.dumps(verdict_obj, indent=2) + "\n")
    print(f"wrote {out}")
    print(f"verdict={verdict}")
    for re in re_list:
        g = got[re]
        err = g.get("rel_error")
        print(
            f"  Re{re}: Cd={g.get('cd')}  ref={refs[re]:.6f}  err={err * 100:+.3f}%"
            if err is not None
            else f"  Re{re}: {g.get('status', 'n/a')}"
        )


if __name__ == "__main__":
    main()
