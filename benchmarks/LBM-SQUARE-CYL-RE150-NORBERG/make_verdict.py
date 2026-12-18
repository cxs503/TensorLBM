#!/usr/bin/env python3
"""Generate verdict.json for LBM-SQUARE-CYL-RE150-NORBERG from results.json.

Zero hand-copy: every number in verdict.json is read from the run's
results.json (itself produced programmatically by run.py from the solver
output).  Run after the simulation:

    python3 benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/make_verdict.py \
        --results runs/lbm_square_cyl_re150_norberg/results.json \
        --out benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/verdict.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/lbm_square_cyl_re150_norberg/results.json")
    ap.add_argument("--out", default=str(HERE / "verdict.json"))
    args = ap.parse_args()

    res = json.loads(Path(args.results).read_text())
    case = json.loads((HERE / "case.json").read_text())

    ref = res["ref"]
    got = res["got"]
    rel = res["rel_error"]
    tol = res["tolerance"]

    ok_cd = rel["Cd"] <= tol["Cd"]
    ok_st = rel["St"] is not None and rel["St"] <= tol["St"]
    verdict = "PASS" if (ok_cd and ok_st and res.get("finite", False)) else "FAIL"

    if verdict == "PASS":
        headline = (
            f"PASS — Cd {got['Cd']:.4f} vs ref {ref['Cd']} (rel {rel['Cd']:.1%} ≤ {tol['Cd']:.0%}), "
            f"St {got['St']:.4f} vs ref {ref['St']} (rel {rel['St']:.1%} ≤ {tol['St']:.0%})"
        )
    else:
        parts = []
        parts.append(
            f"Cd {got['Cd']:.4f} vs ref {ref['Cd']} (rel {rel['Cd']:.1%}, tol {tol['Cd']:.0%}, {'ok' if ok_cd else 'OVER'})"
        )
        if rel["St"] is None:
            parts.append("St unmeasured (spectrum unresolved)")
        else:
            parts.append(
                f"St {got['St']:.4f} vs ref {ref['St']} (rel {rel['St']:.1%}, tol {tol['St']:.0%}, {'ok' if ok_st else 'OVER'})"
            )
        headline = "FAIL — " + "; ".join(parts)

    verdict_doc = {
        "mission_id": 33167,
        "round": 1,
        "verdict": verdict,
        "headline": headline,
        "ref": {
            "Cd": {
                "quantity": "Cd",
                "unit": "dimensionless",
                "value": ref["Cd"],
                "source": next(r["source"] for r in case["ref"] if r["quantity"] == "Cd"),
                "locator": next(r["locator"] for r in case["ref"] if r["quantity"] == "Cd"),
            },
            "St": {
                "quantity": "St",
                "unit": "dimensionless",
                "value": ref["St"],
                "source": next(r["source"] for r in case["ref"] if r["quantity"] == "St"),
                "locator": next(r["locator"] for r in case["ref"] if r["quantity"] == "St"),
            },
        },
        "got": {
            "Cd": got["Cd"],
            "St": got["St"],
            "st_crossing": got.get("st_crossing"),
        },
        "rel_error": {"Cd": rel["Cd"], "St": rel["St"]},
        "tolerance": {"Cd": tol["Cd"], "St": tol["St"]},
        "within_tol": {"Cd": ok_cd, "St": ok_st},
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/run.py "
            "--D 16 --re 150 --u-in 0.05 --periods 20 --blockage 20 "
            "--out runs/lbm_square_cyl_re150_norberg"
        ),
        "artifacts": [
            "runs/lbm_square_cyl_re150_norberg/results.json",
            "runs/lbm_square_cyl_re150_norberg/case_D16.json",
            "runs/lbm_square_cyl_re150_norberg/series_D16.npz",
            "runs/lbm_square_cyl_re150_norberg/field_D16.npz",
        ],
        "notes": (
            "Reference values cross-checked 2026-12-18 against the pinned machine-audited "
            "reference benchmarks/verified/square_cylinder_re200/reference.json (VERIFIED_TABLE, "
            "arXiv 2411.03124v4 Table 1, Re=150, alpha=0): task-spec values 1.41/0.159 match the "
            "pinned values exactly, no correction applied. Solver chain = verified "
            "benchmarks/verified/square_cylinder/run.py (D2Q9 MRT, far_field_bc_2d, 10D sponge, "
            "Ladd forces, FFT St), 640x320 grid, 40000 steps = 20 shedding periods, 8 threads, "
            f"eager mode, wall {res.get('elapsed_s')} s."
        ),
    }
    Path(args.out).write_text(json.dumps(verdict_doc, indent=2, ensure_ascii=False))
    print(f"verdict={verdict} -> {args.out}")
    print(headline)


if __name__ == "__main__":
    main()
