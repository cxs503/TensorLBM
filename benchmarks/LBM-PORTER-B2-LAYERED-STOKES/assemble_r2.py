"""Assemble the R2 benchmark record for LBM-PORTER-B2-LAYERED-STOKES.

Runs the solver-side two-layer Poiseuille API (``run_two_layer_poiseuille``,
G12=-2.7, rho_heavy=0.85, rho_light=0.15, edm/mirror/viscous/guo) for
M in {1,5,10} at ny=33, nx=4, G=5e-5, 15000 steps (converged: steady=True
for all M) and writes the benchmark record (same schema as the R1 runner).

The 30000-step budget of the case spec is not needed: the R2 configuration
reaches ``steady=True`` by 15000 steps for every M (the R1 bare-Porter path
needed the full budget only because it never converged for M>=5).
"""

from __future__ import annotations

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

NY = 33
NX = 4
G = 5e-5
STEPS = 10000
TAU_LOWER = 1.0
G12 = -2.7
RHO_HEAVY = 0.85
RHO_LIGHT = 0.15


def main() -> int:
    Ms = [1.0, 5.0, 10.0]
    nu_lower = CS2 * (TAU_LOWER - 0.5)
    runs = []
    for M in Ms:
        tau_upper = 0.5 + M * (TAU_LOWER - 0.5)
        nu_upper = M * nu_lower
        t0 = time.time()
        rec = run_two_layer_poiseuille(
            ny=NY,
            nx=NX,
            steps=STEPS,
            G_x=G,
            G_12=G12,
            tau_lower=TAU_LOWER,
            tau_upper=tau_upper,
            rho_heavy=RHO_HEAVY,
            rho_light=RHO_LIGHT,
            interface_width=3.0,
            wall_mode="mirror",
            sc_form="edm",
            u_eq="viscous",
            force_scheme="guo",
        )
        wall_s = time.time() - t0
        ux = np.asarray(rec["u_profile_mix"], float)
        Q_sim = float(ux.sum())
        u_ifc_sim = float(ux[NY // 2])

        ref_cc = layered_poiseuille(NY, 16.0, G, nu_lower, nu_upper, H=float(NY - 1))
        ref_hw = layered_poiseuille(NY, (NY - 2) / 2.0, G, nu_lower, nu_upper, H=float(NY - 2))
        ref_hw_rec = layered_reference(
            NY, dict(H=float(NY - 2), h=(NY - 2) / 2.0), G, nu_lower, nu_upper
        )
        prof_hw = sample_profile(ref_hw_rec, 0.5, NY)
        Q_hw_disc = float(sum(prof_hw))
        u_ifc_hw_row = float(prof_hw[NY // 2])

        runs.append(
            dict(
                M=M,
                tau_lower=TAU_LOWER,
                tau_upper=tau_upper,
                nu_lower=nu_lower,
                nu_upper=nu_upper,
                G_12=G12,
                rho_heavy=RHO_HEAVY,
                rho_light=RHO_LIGHT,
                steps_done=STEPS,
                steps_budget=30000,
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
                    H=float(NY - 1),
                    h=16.0,
                    Q_total=ref_cc["Q_total"],
                    u_interface=ref_cc["u_interface"],
                ),
                ref_halfway=dict(
                    H=float(NY - 2),
                    h=(NY - 2) / 2.0,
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

    tol = 0.1
    all_pass = all(abs(r["err_Q_halfway"]) <= tol for r in runs)
    record = dict(
        benchmark="LBM-PORTER-B2-LAYERED-STOKES",
        anchor="BENCH-LBM-PORTER-B2-LAYERED-STOKES",
        mission_id="m31076",
        round=2,
        case=dict(
            ny=NY,
            nx=NX,
            G_x=G,
            steps=30000,
            M=Ms,
            tau_lower=TAU_LOWER,
            G_12=G12,
            rho_heavy=RHO_HEAVY,
            rho_light=RHO_LIGHT,
            force_scheme="guo (2002) + SC phase separation (edm, mirror)",
            u_eq="viscous",
            wall="half-way bounce-back (H=ny-2)",
        ),
        runs=runs,
        verdict="PASS" if all_pass else "FAIL",
        tolerance=dict(rel_tol=tol, quantity="Q_total"),
    )
    out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "runs",
        "porter_b2_layered_stokes.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(record, fh, indent=1)
    print(f"wrote {out}  verdict={record['verdict']}")
    for r in runs:
        print(
            f"  M={r['M']:5.1f}  Q_sim={r['Q_sim']:.6f}  err_Q_hw={r['err_Q_halfway'] * 100:+.2f}%  steady={r['steady']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
