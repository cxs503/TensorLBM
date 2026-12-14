#!/usr/bin/env python3
"""LBM-ROTCYL-RE200-MAGNUS — merge per-case results into the final verdict.

The.json cluster runs are split one-case-per-job (threads=1, because the
loong64 node's torch corrupts memory with threads>1).  Each job writes a
per-case ``case_<alpha>_<radius>.json`` (the run.py verdict for that single
case).  This script reads the four case files and assembles the final
``verdict.json`` with the two-grid span and the shedding-suppression gates.

Usage:
    python3 benchmarks/LBM-ROTCYL-RE200-MAGNUS/merge_verdict.py \
        --cases runs/LBM-ROTCYL-RE200-MAGNUS/case_a1_r16.json \
                 runs/LBM-ROTCYL-RE200-MAGNUS/case_a1_r12.json \
                 runs/LBM-ROTCYL-RE200-MAGNUS/case_a2_r16.json \
                 runs/LBM-ROTCYL-RE200-MAGNUS/case_a2_r12.json \
        --out runs/LBM-ROTCYL-RE200-MAGNUS/verdict.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--out", default="runs/LBM-ROTCYL-RE200-MAGNUS/verdict.json")
    ap.add_argument("--case", default=str(Path(__file__).resolve().parent / "case.json"))
    args = ap.parse_args(argv)

    case = json.loads(Path(args.case).read_text())
    refs = {r["quantity"]: r for r in case["ref"]}
    tol = float(case["tolerance"]["rel_tol"])

    # each case file: {alpha, radius, D, cl_mean, rms_over_mean, ...} + verdict
    per = {}
    for p in args.cases:
        d = json.loads(Path(p).read_text())
        # the run.py verdict embeds got/ref; recover the per-case metrics from
        # the "got" keys and the "gates" section
        alpha = None
        for k in d.get("got", {}):
            if k.startswith("Cl_mean_alpha"):
                alpha = float(k.replace("Cl_mean_alpha", ""))
        if alpha is None:
            raise ValueError(f"no Cl_mean_alpha key in {p}")
        # radius from the repro_cmd or from the case file name
        r = None
        for tok in Path(p).stem.split("_"):
            if tok.startswith("r") and tok[1:].replace(".", "").isdigit():
                r = float(tok[1:])
        if r is None:
            raise ValueError(f"cannot infer radius from {p}")
        per[(alpha, r)] = {
            "cl_mean": float(d["got"][f"Cl_mean_alpha{alpha:g}"]),
            "rms_over_mean": float(d["gates"]["rms_over_mean"][f"alpha{alpha:g}"]),
            "D": 2.0 * r,
        }

    # ---- assemble final verdict ----
    verdict_ref = {}
    verdict_got = {}
    verdict_err = {}
    verdict_pass = {}
    gates = {"two_grid_span_pct": {}, "rms_over_mean": {}}

    for alpha in sorted({a for (a, _) in per}):
        runs = [per[(alpha, r)] for (a, r) in per if a == alpha]
        runs.sort(key=lambda x: -x["D"])
        fine, coarse = runs[0], runs[1]
        qty = f"Cl_mean_alpha{alpha:g}"
        ref_val = float(refs[qty]["value"])
        got = fine["cl_mean"]
        err = abs(got - ref_val) / abs(ref_val)
        span = abs(fine["cl_mean"] - coarse["cl_mean"]) / abs(fine["cl_mean"])
        verdict_ref[qty] = ref_val
        verdict_got[qty] = got
        verdict_err[qty] = round(err, 6)
        verdict_pass[qty] = bool(err <= tol)
        gates["two_grid_span_pct"][f"alpha{alpha:g}"] = round(span * 100, 3)
        gates["rms_over_mean"][f"alpha{alpha:g}"] = fine["rms_over_mean"]
        # gates
        if alpha >= 2:
            verdict_pass[f"gate_steady_alpha{alpha:g}"] = bool(
                fine["rms_over_mean"] < 0.05
            )
        else:
            verdict_pass[f"gate_shed_alpha{alpha:g}"] = bool(
                fine["rms_over_mean"] > 0.05
            )
        verdict_pass[f"two_grid_span_alpha{alpha:g}"] = bool(span < 0.05)

    overall = all(verdict_pass.values())
    verdict = {
        "mission_id": 32190,
        "round": 1,
        "verdict": "PASS" if overall else "FAIL",
        "ref": verdict_ref,
        "got": verdict_got,
        "rel_error": verdict_err,
        "tolerance": {"rel_tol": tol, "quantity": "Cl_mean"},
        "gates": gates,
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-ROTCYL-RE200-MAGNUS/run.py "
            "--re 200 --alpha 1,2 --radius 16,12 --u-in 0.05 --steps 26000 "
            "--warmup 6000 --nx 600 --ny 180 --threads 1 "
            "--out runs/LBM-ROTCYL-RE200-MAGNUS/results.json"
        ),
        "artifacts": [str(Path(args.out))],
        "notes": (
            "Sign convention: ran with spin_ratio = -alpha (clockwise) so the "
            "measured Cl is positive, matching the Mittal & Kumar reference sign "
            "(the in-repo rotating_cylinder.py defines positive spin_ratio as CCW "
            "-> negative Cl; cf. docs/FLETTNER_ROTOR_SAIL_IN23_N03.md). "
            "Magnitude comparison is unaffected. "
            "Cluster friction: the loong64 node's torch corrupts memory with "
            "threads>1 (free(): corrupted unsorted chunks), so each case was run "
            "with --threads 1 (single-threaded, ~120 ms/step)."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
