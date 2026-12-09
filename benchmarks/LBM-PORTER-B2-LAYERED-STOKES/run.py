"""One-click reproducible runner for benchmark LBM-PORTER-B2-LAYERED-STOKES.

R2 (m30899) — solver/case fix: the two-component layered Stokes channel is
driven through the *solver-side* two-layer Poiseuille API
(``tensorlbm.cases.two_layer_poiseuille.run_two_layer_poiseuille``), which
combines the Shan–Chen two-component phase-separation force (``G_12 < 0``,
``sc_form="edm"``, ``wall_mode="mirror"``) with the Guo (2002) second-order
body-force term and the viscosity-weighted (``u_eq="viscous"``) equilibrium
velocity.  This is the configuration that keeps the two components separated
(``phi_contrast = 1``) and reproduces the analytic two-layer Stokes profile
with interface velocity / shear-stress continuity for M in {1,5,10}.

R1 (m30829) established that the *bare* Porter 2012 4th-order explicit forcing
(``tensorlbm.porter_forcing``, no phase-separation force) loses the two-layer
viscosity structure for M >= 5 (the two components diffuse to ~0.5/0.5 and the
profile collapses to a single-phase parabola; |err Q| = 27 % / 37 % for
M = 5 / 10).  The R2 fix therefore adds the phase-separation mechanism that R1
identified as the required capability (xval REPORT.md sec.6).  The Porter
force-PDF path is kept as a sensitivity arm in ``tests/`` (it is unstable with
the SC force, so it is not the acceptance path).

Reference (step 0 of the benchmark protocol, unchanged from R1): the analytic
two-layer solution under the *half-way* wall convention (``H = ny-2 = 31``,
``h = (ny-2)/2 = 15.5``), which is the convention measured by the repo's own
wall-calibration control experiment (``run_sweep.py --mode walls``; REPORT.md
sec.2) and by the xval.  The cell-centre design values (``H = ny-1 = 32``,
``h = 16``) are reported for transparency only.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-PORTER-B2-LAYERED-STOKES/run.py \
        --M 1,5,10 --ny 33 --h 16 --G 5e-5 --out runs/porter_b2_layered_stokes.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    layered_poiseuille,
    layered_reference,
    sample_profile,
)
from tensorlbm.cases.two_layer_poiseuille import run_two_layer_poiseuille  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", default="1,5,10", help="comma-separated viscosity ratios")
    ap.add_argument("--ny", type=int, default=33)
    ap.add_argument("--h", type=float, default=16.0, help="design interface position (cell-centre)")
    ap.add_argument("--G", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--G12", type=float, default=-2.7, help="SC phase-separation coupling")
    ap.add_argument("--rho-heavy", type=float, default=0.85)
    ap.add_argument("--rho-light", type=float, default=0.15)
    ap.add_argument("--out", default="runs/porter_b2_layered_stokes.json")
    args = ap.parse_args(argv)

    Ms = [float(x) for x in args.M.split(",")]
    ny, nx = args.ny, 4
    G = args.G
    steps = args.steps
    tau_lower = 1.0
    nu_lower = CS2 * (tau_lower - 0.5)  # 1/6

    # --- run the simulation for each M ---
    runs = []
    for M in Ms:
        tau_upper = 0.5 + M * (tau_lower - 0.5)
        nu_upper = M * nu_lower
        t0 = time.time()
        rec = run_two_layer_poiseuille(
            ny=ny,
            nx=nx,
            steps=steps,
            G_x=G,
            G_12=args.G12,
            tau_lower=tau_lower,
            tau_upper=tau_upper,
            rho_heavy=args.rho_heavy,
            rho_light=args.rho_light,
            interface_width=3.0,
            wall_mode="mirror",
            sc_form="edm",
            u_eq="viscous",
            force_scheme="guo",
        )
        wall_s = time.time() - t0

        ux = np.asarray(rec["u_profile_mix"], float)
        Q_sim = float(ux.sum())  # sum over all rows (solid rows are 0)
        u_ifc_sim = float(ux[ny // 2])  # row at the half-way interface (y = ny//2 - 0.5)

        # --- references ---
        # cell-centre (design): H = ny-1, h = args.h
        ref_cc = layered_poiseuille(ny, args.h, G, nu_lower, nu_upper, H=float(ny - 1))
        # half-way (verified): H = ny-2, h = (ny-2)/2
        ref_hw = layered_poiseuille(ny, (ny - 2) / 2.0, G, nu_lower, nu_upper, H=float(ny - 2))
        # discrete half-way profile (sampled at the lattice rows, y = j - 0.5)
        ref_hw_rec = layered_reference(
            ny, dict(H=float(ny - 2), h=(ny - 2) / 2.0), G, nu_lower, nu_upper
        )
        prof_hw = sample_profile(ref_hw_rec, 0.5, ny)
        Q_hw_disc = float(sum(prof_hw))
        u_ifc_hw_row = float(prof_hw[ny // 2])  # u(15.5) at row 16

        runs.append(
            dict(
                M=M,
                tau_lower=tau_lower,
                tau_upper=tau_upper,
                nu_lower=nu_lower,
                nu_upper=nu_upper,
                G_12=args.G12,
                rho_heavy=args.rho_heavy,
                rho_light=args.rho_light,
                steps_done=steps,
                steps_budget=steps,
                wall_s=wall_s,
                finite=rec["finite"],
                steady=rec["steady"],
                mass_drift=rec["mass_drift"],
                spurious_mix=rec["spurious_mix"],
                phi_contrast=rec["phi_contrast"],
                interface_crossing=rec["interface_crossing"],
                Q_sim=Q_sim,
                u_ifc_sim=u_ifc_sim,
                u_profile=ux.tolist(),
                alpha_profile=rec["alpha_profile"],
                ref_cellcentre=dict(
                    H=float(ny - 1),
                    h=args.h,
                    Q_total=ref_cc["Q_total"],
                    u_interface=ref_cc["u_interface"],
                ),
                ref_halfway=dict(
                    H=float(ny - 2),
                    h=(ny - 2) / 2.0,
                    Q_total=ref_hw["Q_total"],
                    Q_total_discrete=Q_hw_disc,
                    u_interface=ref_hw["u_interface"],
                    u_interface_row=u_ifc_hw_row,
                ),
                err_Q_cellcentre=(Q_sim - ref_cc["Q_total"]) / ref_cc["Q_total"],
                err_Q_halfway=(Q_sim - ref_hw["Q_total"]) / ref_hw["Q_total"],
                err_u_ifc_cellcentre=(u_ifc_sim - ref_cc["u_interface"]) / ref_cc["u_interface"],
                err_u_ifc_halfway=(u_ifc_sim - u_ifc_hw_row) / u_ifc_hw_row,
            )
        )

    # --- verdict ---
    tol = 0.1
    all_pass = all(abs(r["err_Q_halfway"]) <= tol for r in runs)
    verdict = "PASS" if all_pass else "FAIL"

    record = dict(
        benchmark="LBM-PORTER-B2-LAYERED-STOKES",
        anchor="BENCH-LBM-PORTER-B2-LAYERED-STOKES",
        mission_id="m30899",
        round=2,
        case=dict(
            ny=ny,
            nx=nx,
            G_x=G,
            steps=steps,
            M=Ms,
            tau_lower=tau_lower,
            G_12=args.G12,
            rho_heavy=args.rho_heavy,
            rho_light=args.rho_light,
            force_scheme="guo (2002) + SC phase separation (edm, mirror)",
            u_eq="viscous",
            wall="half-way bounce-back (H=ny-2)",
        ),
        runs=runs,
        verdict=verdict,
        tolerance=dict(rel_tol=tol, quantity="Q_total"),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)

    print("\n" + "=" * 78)
    print(f"verdict: {verdict}  (tolerance {tol * 100:.0f}% on Q_total, all M must pass)")
    for r in runs:
        print(
            f"M={r['M']:5.1f}  Q_sim={r['Q_sim']:.6f}  "
            f"vs cell-centre {r['ref_cellcentre']['Q_total']:.6f} ({r['err_Q_cellcentre'] * 100:+.2f}%)  "
            f"vs half-way {r['ref_halfway']['Q_total']:.6f} ({r['err_Q_halfway'] * 100:+.2f}%)  "
            f"u_ifc_sim={r['u_ifc_sim']:.6f}  steady={r['steady']}  phi={r['phi_contrast']:.3f}"
        )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
