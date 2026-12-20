#!/usr/bin/env python3
"""Independent momentum-budget audit of the E1 Ladd force estimator (T1, m33635).

Runs two short, cheap arms (D=8 and D=12; box=12D; KC=1; beta=100; u0=0.04)
with the repository's own ``run_arm`` and checks the discrete momentum balance

    F_wall(t) = a(t) * N_fluid - dP_f/dt ,   P_f = sum_fluid rho * u_x

where ``a(t)=a0 cos(omega t)`` is the Guo body-force acceleration applied to
fluid nodes only and ``N_fluid`` is the fluid-node count.  Both the first-harmonic
cosine coefficient (the quantity entering C_I) and the pointwise residual are
reported.  The production D=24 trajectory is NOT rerun (323 s single-threaded,
and its stored trace is not tracked in the repository); this is a short local
(<10 min, <=4 threads) estimator-consistency check on the same code path.

Output: ``data/momentum_budget_audit.json`` (all numbers read by the audit
builder; zero hand-copy into the evidence pack).
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    ArmCase,
    harmonic_decompose,
    inertia_coefficient,
    run_arm,
)

OUT = HERE / "data" / "momentum_budget_audit.json"
ARMS = [
    {"D": 8, "box": 12.0, "KC": 1.0, "beta": 100.0, "u0": 0.04},
    {"D": 12, "box": 12.0, "KC": 1.0, "beta": 100.0, "u0": 0.04},
]


def audit_arm(spec: dict, threads: int = 4) -> dict:
    D = int(spec["D"])
    case = ArmCase(
        name=f"budget_D{D}",
        D=D,
        kc=float(spec["KC"]),
        beta=float(spec["beta"]),
        u0=float(spec["u0"]),
        box=float(spec["box"]),
        transient=1.5,
        measure=3.0,
    )
    t0_wall = time.time()
    result, trace = run_arm(case, threads=threads)
    wall_s = time.time() - t0_wall

    t = np.asarray(trace["t"], dtype=float)
    F = np.asarray(trace["F_mem"], dtype=float)
    U = np.asarray(trace["U"], dtype=float)
    rs = np.asarray(trace["rho_sum"], dtype=float)
    P = U * rs  # total fluid x-momentum: sum(rho u_x) = U * sum(rho)
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
    T = 2.0 * math.pi / omega
    geo = result["geometry"]
    n_fluid = int(result["numerics"]["n_fluid"])

    a = a0 * np.cos(omega * t)
    dP = np.empty_like(P)
    dP[1:] = P[1:] - P[:-1]
    dP[0] = np.nan
    force_body = a * n_fluid
    balance = F - (force_body - dP)

    t_meas = float(result["numerics"]["measure_start_step"])
    t_end = t_meas + case.measure * T
    m = (t >= t_meas) & (t < t_end)

    decF = harmonic_decompose(t, F, omega, t0=t_meas, t1=t_end, nh=2)
    decA = harmonic_decompose(t, force_body, omega, t0=t_meas, t1=t_end, nh=2)
    decdP = harmonic_decompose(t, dP, omega, t0=t_meas, t1=t_end, nh=2)
    decbal = harmonic_decompose(t, balance, omega, t0=t_meas, t1=t_end, nh=2)

    D_half = float(geo["D_halfway"])
    F_cos_budget = decA["cos"] - decdP["cos"]
    c_i_e1 = inertia_coefficient(decF["cos"], a0, D_half)
    c_i_budget = inertia_coefficient(F_cos_budget, a0, D_half)
    sig_rms = float(np.sqrt(np.mean(F[m] ** 2)))
    bal_rms = float(np.sqrt(np.mean(balance[m] ** 2)))
    bal_max = float(np.max(np.abs(balance[m])))
    return {
        "case": {
            "D": D,
            "box": float(spec["box"]),
            "KC": float(spec["KC"]),
            "beta": float(spec["beta"]),
            "u0": float(spec["u0"]),
            "n_steps": int(result["numerics"]["n_steps"]),
            "nx": int(result["numerics"]["nx"]),
            "n_fluid": n_fluid,
            "omega": omega,
            "a0": a0,
            "T_steps": T,
            "measure_window": [t_meas, t_end],
        },
        "geometry": {
            "D_area": float(geo["D_area"]),
            "D_halfway": D_half,
            "n_solid": float(geo["n_solid"]),
            "perimeter_cells": float(geo["perimeter_cells"]),
        },
        "wall_s": wall_s,
        "E1_harmonic": {
            "F_cos": decF["cos"],
            "F_sin": decF["sin"],
            "resid_rel": decF["resid_rel"],
        },
        "momentum_budget_harmonic": {
            "body_force_cos": decA["cos"],
            "body_force_sin": decA["sin"],
            "dP_discrete_cos": decdP["cos"],
            "dP_discrete_sin": decdP["sin"],
            "F_cos_budget": F_cos_budget,
        },
        "C_I_E1_halfway": c_i_e1,
        "C_I_budget_halfway": c_i_budget,
        "C_I_budget_vs_E1_rel": abs(c_i_budget - c_i_e1) / abs(c_i_e1),
        "balance_pointwise": {
            "rms": bal_rms,
            "max_abs": bal_max,
            "rms_over_F_rms": bal_rms / sig_rms,
            "max_over_F_rms": bal_max / sig_rms,
        },
        "balance_harmonic": {
            "cos": decbal["cos"],
            "sin": decbal["sin"],
            "cos_over_F_cos": abs(decbal["cos"]) / abs(decF["cos"]),
        },
        "achieved": result["achieved"],
        "E2_traction_halfway_C_I": result["kpi"]["E2_trac_halfway"]["C_I"],
    }


def main() -> int:
    arms = []
    for spec in ARMS:
        arm = audit_arm(spec)
        arms.append(arm)
        print(
            f"[budget] D={arm['case']['D']}: E1={arm['C_I_E1_halfway']:.6f} "
            f"budget={arm['C_I_budget_halfway']:.6f} "
            f"rel={100 * arm['C_I_budget_vs_E1_rel']:.3f}% "
            f"wall={arm['wall_s']:.1f}s",
            flush=True,
        )
    payload = {
        "schema": "t1_momentum_budget_audit/v1",
        "mission_id": 33635,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "equation": "F_wall(t) = a(t)*N_fluid - dP_f/dt, P_f = sum_fluid rho*u_x",
        "note": (
            "Short local audit runs (D=8,12; box=12D; KC=1; beta=100) on the same "
            "run_arm code path; production D=24 is not rerun."
        ),
        "arms": arms,
        "summary": {
            "max_C_I_budget_vs_E1_rel": max(a["C_I_budget_vs_E1_rel"] for a in arms),
            "D_audited": [a["case"]["D"] for a in arms],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
