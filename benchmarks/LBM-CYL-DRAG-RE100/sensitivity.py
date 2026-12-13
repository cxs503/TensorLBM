#!/usr/bin/env python3
"""LBM-CYL-DRAG-RE100 — sensitivity study driver (blockage / Mach / model).

Runs a list of case variants (each a modified copy of ``case.json``) through
:func:`benchmarks.LBM-CYL-DRAG-RE100.run.run` and writes one JSON summary with
the measured Cd / St of every variant plus the reference comparison.

The study answers three questions that the previous round could not:

* **blockage** — how far the finite lateral extent of the free-stream domain
  biases the drag (the lateral faces of ``far_field_bc_2d`` are clamped to the
  free-stream equilibrium, so the domain height is a physical parameter);
* **Mach** — how much of the previous round's drag error was compressibility
  (the old case ran at Ma = 0.54);
* **model** — BGK vs MRT collision and with/without a downstream sponge.

Usage
-----
    PYTHONPATH=src python3 benchmarks/LBM-CYL-DRAG-RE100/sensitivity.py \
        --suite study1 --out runs/sens-study1

The variants are executed sequentially; on a 128-core node the suite can be
split across processes with ``--only <name>``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _case(base: dict, **over) -> dict:
    case = json.loads(json.dumps(base))
    case["params"].update(over)
    return case


def suite_study1(base: dict) -> dict[str, dict]:
    """Blockage / Mach / collision study at D = 16 (trend resolution)."""
    common = dict(D=16, steps=30000, warmup_steps=15000, threads=16)
    return {
        # --- lateral extent (blockage D/H = 5 %, 2.5 %, 1.67 %) ---
        "h20_u005": _case(base, domain="25x20", u_in=0.05, **common),
        "h40_u005": _case(base, domain="25x40", u_in=0.05, **common),
        "h60_u005": _case(base, domain="25x60", u_in=0.05, **common),
        # --- Mach number (weakly compressible limit) ---
        "h40_u010": _case(base, domain="25x40", u_in=0.1, **common),
        # --- collision model and outlet sponge ---
        "h40_u005_mrt": _case(base, domain="25x40", u_in=0.05, collision="MRT", **common),
        "h40_u005_sponge": _case(
            base, domain="25x40", u_in=0.05, sponge_D=8.0, **common
        ),
    }


def suite_re20(base: dict) -> dict[str, dict]:
    """Steady Re = 20 probe (no shedding) — clean drag for blockage studies."""
    common = dict(D=12, Re=20.0, steps=20000, warmup_steps=12000, threads=16)
    return {
        "re20_h20": _case(base, domain="20x20", u_in=0.05, **common),
        "re20_h40": _case(base, domain="20x40", u_in=0.05, **common),
        "re20_h80": _case(base, domain="20x80", u_in=0.05, **common),
    }


SUITES = {"study1": suite_study1, "re20": suite_re20}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=str(HERE / "case.json"))
    ap.add_argument("--suite", default="study1", choices=sorted(SUITES))
    ap.add_argument("--out", default="runs/sens")
    ap.add_argument("--only", default=None, help="run a single variant of the suite")
    ap.add_argument("--no-snapshot", action="store_true")
    args = ap.parse_args(argv)

    from run import run as run_case  # noqa: PLC0415  (same directory)

    base = json.loads(Path(args.case).read_text())
    variants = SUITES[args.suite](base)
    if args.only:
        variants = {args.only: variants[args.only]}

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    sfile = out_root / "summary.json"
    if sfile.exists():
        summary = json.loads(sfile.read_text())

    for name, case in variants.items():
        print(f"=== variant {name} ===", flush=True)
        t0 = time.time()
        res = run_case(
            case,
            out_root / name,
            snapshot=not args.no_snapshot,
            checkpoint_every=4000,
        )
        summary[name] = {
            "domain_D": res["domain_D"],
            "blockage": res["blockage"],
            "D": res["D"],
            "u_in": res["u_in"],
            "ma": res["ma"],
            "tau": res["tau"],
            "collision": res["collision"],
            "steps": res["steps"],
            "cd": res["cd"],
            "cd_pair_estimator": res["cd_pair_estimator"],
            "cd_legacy_sum_estimator": res["cd_legacy_sum_estimator"],
            "st": res["st"],
            "st_crossing": res["st_crossing"],
            "cl_amp": res["cl_amp"],
            "cd_drift_pct": res["cd_drift_pct"],
            "err_cd": res["benchmark"]["err"]["Cd_mean"],
            "err_st": res["benchmark"]["err"]["St"],
            "wall_s": round(time.time() - t0, 1),
        }
        sfile.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
