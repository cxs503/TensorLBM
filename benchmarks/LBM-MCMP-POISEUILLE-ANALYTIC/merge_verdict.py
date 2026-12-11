"""Merge shard cell records into the final verdict for LBM-MCMP-POISEUILLE-ANALYTIC.

The sweep runner (run.py) is shardable (--shard/--nshards); each shard writes
its own cell JSONs to ``runs/cells/`` and a per-shard aggregate to
``runs/mcmp_poiseuille_analytic_shard{i}.json``.  This script collects all
cell records (from the local ``runs/cells/`` directory, or from a list of
fetched shard tarballs) and recomputes the four predeclared gates exactly as
``run.py::main`` does, so the final verdict is machine-assembled (no
hand-copied numbers).

Usage::

    python3 benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/merge_verdict.py \
        --cells-dir runs/cells \
        --out runs/mcmp_poiseuille_analytic_merged.json \
        --verdict benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/verdict.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Predeclared gates (must match run.py / case.json)
TOL_IFC = 0.05          # interface_position rel_tol
TOL_Q = 0.10            # flow rate vs analytic (secondary)
SPURIOUS_THRESH = 0.005  # spurious current absolute upper bound


def load_cells(cells_dir: str) -> list[dict]:
    """Load all cell JSONs from a directory (one file per cell, tag-named)."""
    cells = []
    if not os.path.isdir(cells_dir):
        raise FileNotFoundError(f"cells dir not found: {cells_dir}")
    for fn in sorted(os.listdir(cells_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(cells_dir, fn)) as fh:
            cells.append(json.load(fh))
    return cells


def aggregate(cells: list[dict]) -> dict:
    """Recompute the four predeclared gates over all cells (run.py::main logic)."""
    scored = [c for c in cells if not c.get("interrupted")]
    if not scored:
        raise ValueError("no scored cells")
    all_finite = all(c.get("finite", False) for c in scored)
    all_stratified = all(c.get("stratified", False) for c in scored)
    max_ifc_err = max(c["interface_position_error"] for c in scored)
    max_drift = max(c["flow_rate_drift"] for c in scored)
    max_spurious = max(c["spurious_ratio"] for c in scored)
    max_Q_err = max(abs(c["Q_error"]) for c in scored)
    max_u_ifc_err = max(abs(c["u_interface_error"]) for c in scored)

    ifc_pass = max_ifc_err <= TOL_IFC
    flow_pass = all(c["flow_rate_drift"] <= TOL_IFC * c["f"] for c in scored)
    spurious_pass = max_spurious < SPURIOUS_THRESH
    q_pass = max_Q_err <= TOL_Q
    verdict = (
        "PASS"
        if (all_finite and all_stratified and ifc_pass and flow_pass and spurious_pass and q_pass)
        else "FAIL"
    )
    return dict(
        n_cells=len(scored),
        all_finite=all_finite,
        all_stratified=all_stratified,
        max_interface_position_error=max_ifc_err,
        max_flow_rate_drift=max_drift,
        max_spurious_ratio=max_spurious,
        max_Q_error=max_Q_err,
        max_u_interface_error=max_u_ifc_err,
        ifc_pass=ifc_pass,
        flow_pass=flow_pass,
        spurious_pass=spurious_pass,
        q_pass=q_pass,
        verdict=verdict,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells-dir", default="runs/cells")
    ap.add_argument("--out", default="runs/mcmp_poiseuille_analytic_merged.json")
    ap.add_argument("--verdict", default="benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/verdict.json")
    ap.add_argument("--mission-id", default="31314")
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args(argv)

    cells = load_cells(args.cells_dir)
    agg = aggregate(cells)

    # Per-cell gate table (for the verdict)
    per_cell = []
    for c in sorted(cells, key=lambda x: (x["M"], x["H"], x["f"])):
        if c.get("interrupted"):
            per_cell.append(dict(tag=c["tag"], M=c["M"], H=c["H"], f=c["f"], interrupted=True))
            continue
        per_cell.append(
            dict(
                tag=c["tag"],
                M=c["M"],
                H=c["H"],
                f=c["f"],
                ny=c["ny"],
                tau_upper=c["tau_upper"],
                nu_lower=c["nu_lower"],
                nu_upper=c["nu_upper"],
                finite=c["finite"],
                steady=c["steady"],
                stratified=c["stratified"],
                phi_contrast=c["phi_contrast"],
                initial_fraction=c["initial_fraction"],
                final_fraction=c["final_fraction"],
                interface_crossing=c["interface_crossing"],
                interface_position_error=c["interface_position_error"],
                flow_rate_drift=c["flow_rate_drift"],
                u_max_mix=c["u_max_mix"],
                spurious_mix=c["spurious_mix"],
                spurious_ratio=c["spurious_ratio"],
                Q_mix=c["Q_mix"],
                Q_analytic=c["Q_analytic"],
                Q_error=c["Q_error"],
                u_interface=c["u_interface"],
                u_interface_analytic=c["u_interface_analytic"],
                u_interface_error=c["u_interface_error"],
                runtime=c["runtime"],
            )
        )

    record = dict(
        mission_id=args.mission_id,
        round=args.round,
        benchmark="LBM-MCMP-POISEUILLE-ANALYTIC",
        anchor="BENCH-LBM-MCMP-POISEUILLE-ANALYTIC",
        verdict=agg["verdict"],
        ref=dict(
            interface_position=0.5,
            flow_rate=0.0,
            spurious_current=0.005,
            tolerance=dict(rel_tol=TOL_IFC, quantity="interface_position"),
        ),
        got=dict(
            max_interface_position_error=agg["max_interface_position_error"],
            max_flow_rate_drift=agg["max_flow_rate_drift"],
            max_spurious_ratio=agg["max_spurious_ratio"],
            max_Q_error=agg["max_Q_error"],
            max_u_interface_error=agg["max_u_interface_error"],
        ),
        rel_error=dict(
            # flow_rate ref = 0.0 -> relative error undefined; report absolute drift
            interface_position=agg["max_interface_position_error"],
            flow_rate="n/a (ref=0.0; absolute drift reported)",
            spurious_current=agg["max_spurious_ratio"],
        ),
        tolerance=dict(
            interface_position=dict(rel_tol=TOL_IFC),
            flow_rate=dict(absolute="<= 0.05 * f"),
            spurious_current=dict(absolute="< 0.005"),
            flow_rate_Q=dict(rel_tol=TOL_Q),
        ),
        gates=dict(
            all_finite=agg["all_finite"],
            all_stratified=agg["all_stratified"],
            interface_position=agg["ifc_pass"],
            flow_rate=agg["flow_pass"],
            spurious_current=agg["spurious_pass"],
            flow_rate_Q=agg["q_pass"],
        ),
        per_cell=per_cell,
        aggregate=agg,
        repro_cmd=(
            "PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/run.py "
            "--model mcmp --M 1,3,5 --H 32,64,96 --f 0.5,0.25 --steps 30000 "
            "--out runs/mcmp_poiseuille_analytic.json"
        ),
        artifacts=[
            "benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/case.json",
            "benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/run.py",
            "benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/merge_verdict.py",
            "runs/mcmp_poiseuille_analytic.json",
        ],
        notes=(
            "18-cell MCMP layered-Poiseuille sweep (M=1,3,5 x H=32,64,96 x f=0.5,0.25), "
            "30000 steps, D2Q9 BGK + Guo, mirror walls, G_12=-2.5, u_eq=viscous. "
            "Interface-position and flow-rate (zero-advection) gates are the primary "
            "verification; the spurious-current gate (max|u_y,mix|/max|u_x,mix| < 0.005) "
            "is the known Shan-Chen flat-interface limitation (see "
            "benchmarks/LBM-MCMP-POISEUILLE-SYM/verdict.json and "
            "benchmarks/verified/mcmp_stratified_poiseuille/REPORT.md sec.14)."
        ),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)
    if args.verdict:
        os.makedirs(os.path.dirname(os.path.abspath(args.verdict)), exist_ok=True)
        with open(args.verdict, "w") as fh:
            json.dump(record, fh, indent=1)

    print(f"VERDICT: {agg['verdict']}  ({agg['n_cells']} cells)")
    print(f"  max interface_position_error = {agg['max_interface_position_error'] * 100:.2f}%")
    print(f"  max flow_rate_drift          = {agg['max_flow_rate_drift']:.5f}")
    print(f"  max spurious_ratio           = {agg['max_spurious_ratio']:.5f}")
    print(f"  max |Q_error|                = {agg['max_Q_error'] * 100:.2f}%")
    print(f"  wrote {args.out}")
    if args.verdict:
        print(f"  wrote {args.verdict}")
    return 0 if agg["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
