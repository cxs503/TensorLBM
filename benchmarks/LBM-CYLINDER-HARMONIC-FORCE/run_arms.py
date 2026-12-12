#!/usr/bin/env python3
"""LBM-CYLINDER-HARMONIC-FORCE — run the predeclared arm set and dump a summary.

Runs the main case (D=24, box=12D, KC=1, beta=100, 2700 steps = 3 measurement
periods after a 1.5-period transient) plus a resolution ladder (D=16, D=32 at
box=12D) and a box-size arm (box=8D, D=24) for the convergence/sensitivity
section of the R2 report.  All arms reuse ``tensorlbm.oscillatory_cylinder_inertia.run_arm``
(D2Q9 BGK + Guo harmonic body force, halfway bounce-back, E1 Ladd momentum
exchange + E2 traction cross-check).  Single-threaded (threads>1 triggers the
glibc heap-corruption crash observed on cluster node n315 in m31513).

Output: ``runs/cyl_harmonic_arms/summary.json`` (one row per arm, zero-hand-copy).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    ArmCase,
    potential_reference,
    run_arm,
    stokes_cylinder_coefficients,
)

REF = 1.0
REL_TOL = 0.05


def run_one(name: str, D: int, box: float, steps_target: int) -> dict:
    """Run one arm; return the result dict + a compact summary row."""
    T = 1.0 * D / 0.04  # KC=1, u0=0.04
    transient = 1.5
    measure = max(1, int(round(steps_target / T - transient)))
    n_steps = int(round((transient + measure) * T))
    case = ArmCase(
        name=name,
        D=D,
        kc=1.0,
        beta=100.0,
        u0=0.04,
        box=box,
        transient=transient,
        measure=float(measure),
    )
    result, trace = run_arm(case, threads=1)
    result["status"] = "ok"

    kpi = result["kpi"]
    geo = result["geometry"]
    nx = int(round(box * D))
    pot = potential_reference(nx, nx, D)
    stokes = stokes_cylinder_coefficients(100.0)

    cm_h = kpi["E1_mem_halfway"]["C_I"]
    cm_a = kpi["E1_mem_area"]["C_I"]
    cm_e2_h = kpi["E2_trac_halfway"]["C_I"]
    cq_h = kpi["E1_mem_halfway"]["C_Q"]

    row = {
        "name": name,
        "D_input": D,
        "box_D": box,
        "n_steps": n_steps,
        "D_halfway": geo["D_halfway"],
        "D_area": geo["D_area"],
        "CM_E1_halfway": cm_h,
        "CM_E1_area": cm_a,
        "CM_E2_trac_halfway": cm_e2_h,
        "CQ_E1_halfway": cq_h,
        "rel_err_E1_halfway_vs_1": abs(cm_h - REF) / REF,
        "rel_err_E1_area_vs_1": abs(cm_a - REF) / REF,
        "rel_err_E2_halfway_vs_1": abs(cm_e2_h - REF) / REF,
        "ref_potential_ca": pot["c_a"],
        "ref_potential_ca_area": pot["c_a_area"],
        "ref_potential_ca_halfway": pot["c_a_halfway"],
        "ref_stokes_CI": stokes["C_I_viscous"],
        "ref_combined_area": pot["c_a_area"] * stokes["C_I_viscous"],
        "ref_combined_halfway": pot["c_a_halfway"] * stokes["C_I_viscous"],
        "rel_err_E1_halfway_vs_combined_area": abs(cm_h - pot["c_a_area"] * stokes["C_I_viscous"])
        / (pot["c_a_area"] * stokes["C_I_viscous"]),
        "rel_err_E1_halfway_vs_combined_halfway": abs(
            cm_h - pot["c_a_halfway"] * stokes["C_I_viscous"]
        )
        / (pot["c_a_halfway"] * stokes["C_I_viscous"]),
        "a0_over_nominal": result["achieved"]["a0_over_nominal"],
        "KC_halfway": result["achieved"]["KC_halfway"],
        "beta_halfway": result["achieved"]["beta_halfway"],
        "Re_halfway": result["achieved"]["Re_halfway"],
        "U_resid_rel": result["achieved"]["U_resid_rel"],
        "stability_ok": result["stability_ok"],
        "wall_s": result["numerics"]["wall_s"],
        "trace": {
            k: (trace[k] if k in ("t", "F_mem", "F_trac", "U") else None)
            for k in ("t", "F_mem", "F_trac", "U")
        },
    }
    return row


def main() -> int:
    out_root = Path("runs/cyl_harmonic_arms")
    out_root.mkdir(parents=True, exist_ok=True)

    arms = [
        ("base_d24_box12", 24, 12.0, 2700),  # headline (case.json config)
        ("res16_d16_box12", 16, 12.0, 2700),  # resolution ladder
        ("res32_d32_box12", 32, 12.0, 2700),  # resolution ladder
        ("box8_d24", 24, 8.0, 2700),  # box-size sensitivity (vs m31052)
    ]
    rows = []
    for name, D, box, steps in arms:
        print(f"[run] {name}: D={D} box={box}D steps~{steps}", flush=True)
        try:
            row = run_one(name, D, box, steps)
            row["status"] = "ok"
        except Exception as exc:  # honest failure, recorded
            row = {
                "name": name,
                "D_input": D,
                "box_D": box,
                "status": "failed",
                "failure_reason": repr(exc),
            }
        rows.append(row)
        # keep the trace out of the summary (it is large); save per-arm npz
        if row.get("status") == "ok" and row.get("trace"):
            import numpy as np

            tr = row.pop("trace")
            np.savez_compressed(out_root / f"{name}_trace.npz", **tr)
        (out_root / f"{name}.json").write_text(
            json.dumps({k: v for k, v in row.items() if k != "trace"}, indent=2, sort_keys=True)
            + "\n"
        )
        print(
            json.dumps(
                {
                    k: row.get(k)
                    for k in (
                        "status",
                        "CM_E1_halfway",
                        "CM_E1_area",
                        "CM_E2_trac_halfway",
                        "rel_err_E1_halfway_vs_1",
                        "rel_err_E1_halfway_vs_combined_area",
                    )
                },
                indent=2,
                default=str,
            ),
            flush=True,
        )

    summary = {"mission_id": 31639, "round": 2, "ref": REF, "rel_tol": REL_TOL, "arms": rows}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("WROTE", out_root / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
