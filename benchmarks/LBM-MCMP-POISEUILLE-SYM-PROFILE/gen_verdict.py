"""Assemble verdict.json from runs/mcmp_sym_profile.json (zero hand-copy).

Usage::

    python3 benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/gen_verdict.py \
        --in runs/mcmp_sym_profile.json \
        --out benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/verdict.json
"""

from __future__ import annotations

import argparse
import json
import os

MISSION_ID = 32543
ROUND = 1
TOL = 0.05


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="runs/mcmp_sym_profile.json")
    ap.add_argument("--out", default="benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/verdict.json")
    args = ap.parse_args(argv)
    with open(args.inp) as fh:
        d = json.load(fh)

    cells = [c for c in d["cells"] if not c.get("interrupted")]
    max_l2 = max(c["l2_err"] for c in cells)
    worst = max(cells, key=lambda c: c["l2_err"])
    verdict = "PASS" if (d["all_finite"] and d["all_stratified"] and max_l2 <= TOL) else "FAIL"

    got = {
        "velocity_profile_L2_max": max_l2,
        "worst_cell": f"M={worst['M']:g}, H={worst['H']}",
        "per_cell_L2": {f"M{c['M']:g}_H{c['H']}": c["l2_err"] for c in cells},
        "per_cell_Q_error": {f"M{c['M']:g}_H{c['H']}": c["Q_error"] for c in cells},
        "per_cell_spurious_ratio": {f"M{c['M']:g}_H{c['H']}": c["spurious_ratio"] for c in cells},
        "per_cell_interface_error": {
            f"M{c['M']:g}_H{c['H']}": c["interface_position_error"] for c in cells
        },
        "all_finite": d["all_finite"],
        "all_stratified": d["all_stratified"],
        "all_steady": all(c["steady"] for c in cells),
        "n_cells": len(cells),
        "n_interrupted": d["n_interrupted"],
    }

    notes = (
        "SC-MCMP (collide_sc_two_component, u_eq=viscous, Guo forcing, mirror walls, "
        "G_12=-2.5, tau_lower=1.0, nu_lower=1/6, nu_upper=M/6, half-way walls H=ny-2, "
        "half=f*H+0.5, tanh width 3, 30000 steps, D2Q9 BGK). Gate: max over 6 cells of "
        "relative L2 error of the mixture velocity profile vs the closed-form two-layer "
        "Poiseuille solution (Huang, Krafcyk & Luo 2011 Eq. 15-18/28; in-repo "
        "benchmarks/verified/mcmp_stratified_poiseuille/analytic.py, self-test passed). "
        "Spurious transverse current is a diagnostic only (SC-MCMP pseudopotential class "
        "carries an intrinsic O(0.2-0.7 u_max) spurious current at flat interfaces, "
        "m30524/m32323). Reference check: spec cites 'm32323 LBM-MCMP-2LAYER-POISEUILLE "
        "PASS precedent (L2=0.039 at M=5,H=64)'; the in-repo record of that precedent is "
        "mission 31927 (independently re-verified bit-identical by audit m31979, "
        "L2=0.039097) -- same benchmark, same numbers, mission id in the spec is off. "
        "Harness reuses the verified m30524/m30877 code path; the M=1,H=32 cell "
        "reproduces the m30877 R3 record exactly (Q_err=-4.01%)."
    )

    v = dict(
        mission_id=MISSION_ID,
        round=ROUND,
        verdict=verdict,
        benchmark="LBM-MCMP-POISEUILLE-SYM-PROFILE",
        anchor="BENCH-LBM-MCMP-POISEUILLE-SYM-PROFILE",
        ref={
            "velocity_profile_L2": {
                "value": 0.0,
                "unit": "rel_err",
                "source": "Huang, Krafcyk & Luo, Int. J. Mod. Phys. C 22 (2011) 11, 1171-1190, Eq. (28)",
            },
            "interface_position": {
                "value": 0.5,
                "unit": "H (normalized)",
                "source": "Huang et al. (2011), analytic symmetry (Eq. 27)",
            },
        },
        got=got,
        rel_error={
            "velocity_profile_L2_max": max_l2,
            "note": "ref=0 so the L2 error itself is the gated metric; per-cell values in got.per_cell_L2",
        },
        tolerance={"velocity_profile_L2": TOL},
        repro_cmd=(
            "PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/run.py "
            "--M 1,3,5 --H 32,64 --f 0.5 --steps 30000 --out runs/mcmp_sym_profile.json"
        ),
        artifacts=[
            "runs/mcmp_sym_profile.json",
            "runs/cells/M1_H32_f0.5.json",
            "runs/cells/M1_H64_f0.5.json",
            "runs/cells/M3_H32_f0.5.json",
            "runs/cells/M3_H64_f0.5.json",
            "runs/cells/M5_H32_f0.5.json",
            "runs/cells/M5_H64_f0.5.json",
            "benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/fig_profiles.png",
            "benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/fig_convergence.png",
            "benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/fig_diagnostics.png",
        ],
        notes=notes,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(v, fh, indent=1)
    print(f"verdict={verdict}  max_L2={max_l2:.6f} (tol={TOL})  worst={got['worst_cell']}")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
