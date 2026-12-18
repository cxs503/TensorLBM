#!/usr/bin/env python3
"""LBM-OSC-CYL-INERTIA-CM2 — Morison inertia coefficient C_M vs 2.0.

Reuses ``tensorlbm.oscillatory_cylinder_inertia.run_arm`` (D2Q9 BGK + Guo
harmonic body force, halfway bounce-back, E1 Ladd momentum exchange) for the
predeclared 3-resolution ladder ``{D=16, 24, 32}`` at KC=1, beta=100, and
computes C_M by Morison least-squares on the E1 force with the *measured*
box-mean velocity U(t) (2-harmonic fit, analytic derivative).

Pass rule (predeclared, see case.json / historical_survey/predeclared.json):
    |C_M(E1, D_halfway) - 2.00| / 2.00 <= 15% at the finest resolution
    AND >= 2 of the 3 resolutions pass.

Usage:
    PYTHONPATH=src python benchmarks/LBM-OSC-CYL-INERTIA-CM2/run.py --out runs/osc_cyl_cm2
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import CASES, run_arm  # noqa: E402

REF = 2.0
REL_TOL = 0.15
LADDER = ("res16", "base", "res32")  # D = 16, 24, 32 (finest = res32)


def harmonic_fit(y: np.ndarray, omega: float, t: np.ndarray, nh: int = 2) -> np.ndarray:
    """Least-squares fit y ~ dc + sum_k [a_k cos(k w t) + b_k sin(k w t)]."""
    cols = [np.ones_like(t, dtype=float)]
    for k in range(1, nh + 1):
        cols += [np.cos(k * omega * t), np.sin(k * omega * t)]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def morison_ls(
    F: np.ndarray, U: np.ndarray, dU: np.ndarray, D_h: float, rho: float = 1.0
) -> tuple[float, float]:
    """Morison least-squares F = C_M rho V dU/dt + 0.5 C_D rho D U|U| -> (C_M, C_D)."""
    V = math.pi * D_h**2 / 4.0
    b1 = rho * V * dU
    b2 = 0.5 * rho * D_h * U * np.abs(U)
    B = np.stack([b1, b2], axis=1)
    G = B.T @ B
    rhs = B.T @ F
    cm, cd = np.linalg.solve(G, rhs)
    return float(cm), float(cd)


def cm_from_trace(result: dict, trace: dict) -> dict:
    """C_M (E1, Morison LS) + cross-checks from the run_arm trace."""
    t = np.asarray(trace["t"], dtype=float)
    F = np.asarray(trace["F_mem"], dtype=float)        # E1 Ladd momentum exchange
    F_trac = np.asarray(trace["F_trac"], dtype=float)  # E2 traction (module cross-check)
    U = np.asarray(trace["U"], dtype=float)            # measured box-mean velocity
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
    T = result["numerics"]["T_steps"]
    i0 = result["numerics"]["measure_start_step"]
    D_h = result["geometry"]["D_halfway"]
    D_a = result["geometry"]["D_area"]
    n_fluid = result["numerics"]["n_fluid"]

    sl = slice(i0, None)
    sl_m = slice(i0, len(t) - 1)  # drop last sample (central difference is NaN there)
    coef = harmonic_fit(U[sl], omega, t[sl], nh=2)
    u_cos, u_sin = coef[1], coef[2]
    dU = -omega * u_cos * np.sin(omega * t[sl_m]) + omega * u_sin * np.cos(omega * t[sl_m])
    U_meas = U[sl_m]
    F_meas = F[sl_m]
    F_trac_meas = F_trac[sl_m]

    cm_h, cd_h = morison_ls(F_meas, U_meas, dU, D_h)
    cm_a, cd_a = morison_ls(F_meas, U_meas, dU, D_a)
    cm_trac_h, _ = morison_ls(F_trac_meas, U_meas, dU, D_h)

    # E2 fluid momentum budget F_cyl = sum_fluid a(t) - dP/dt (independent cross-check)
    # P = rho * U * N_fluid ; a_ext = a0 cos(w t) * N_fluid  (rho = 1)
    a_ext = a0 * np.cos(omega * t[sl_m]) * n_fluid
    P = U_meas * n_fluid
    dP = np.gradient(P, t[sl_m])
    F2 = a_ext - dP
    cm_e2, _ = morison_ls(F2, U_meas, dU, D_h)

    return {
        "case": result["case"]["name"],
        "D_input": result["case"]["D"],
        "D_halfway": D_h,
        "D_area": D_a,
        "CM_E1_halfway": cm_h,
        "CD_E1_halfway": cd_h,
        "CM_E1_area": cm_a,
        "CM_E2_trac_halfway": cm_trac_h,
        "CM_E2_budget_halfway": cm_e2,
        "CM_harmonic_halfway": 1.0 + result["kpi"]["E1_mem_halfway"]["C_I"],
        "CM_harmonic_area": 1.0 + result["kpi"]["E1_mem_area"]["C_I"],
        "err_pct_halfway": 100.0 * (cm_h - REF) / REF,
        "err_pct_area": 100.0 * (cm_a - REF) / REF,
        "pass_halfway": abs(cm_h - REF) / REF <= REL_TOL,
        "pass_area": abs(cm_a - REF) / REF <= REL_TOL,
        "stability_ok": bool(result["stability_ok"]),
        "wall_s": result["numerics"]["wall_s"],
        "n_steps": result["numerics"]["n_steps"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/osc_cyl_cm2")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in LADDER:
        case = CASES[name]
        print(f"[run] {name}: D={case.D} KC={case.kc} beta={case.beta} box={case.box}D", flush=True)
        try:
            result, trace = run_arm(case, threads=args.threads)
            cm = cm_from_trace(result, trace)
            cm["status"] = "ok"
        except Exception as exc:  # honest failure, recorded
            cm = {"case": name, "status": "failed", "failure_reason": repr(exc)}
            result, trace = {}, {}
        rows.append(cm)
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        if result:
            (d / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            np.savez_compressed(d / "trace.npz", **trace)
        (d / "cm.json").write_text(json.dumps(cm, indent=2, sort_keys=True) + "\n")
        print(json.dumps({k: cm.get(k) for k in
                          ("status", "CM_E1_halfway", "CM_E1_area", "err_pct_halfway",
                           "err_pct_area", "pass_halfway", "pass_area")}, indent=2), flush=True)

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if len(ok_rows) < 3:
        verdict = "FAIL"
        notes = "incomplete ladder (fewer than 3 successful resolutions); see per-case status"
    else:
        finest = ok_rows[-1]
        n_pass = sum(r["pass_halfway"] for r in ok_rows)
        verdict = "PASS" if (finest["pass_halfway"] and n_pass >= 2) else "FAIL"
        notes = (
            f"finest (res32) |C_M-2|/2 = {abs(finest['CM_E1_halfway'] - REF) / REF:.4f} "
            f"({finest['err_pct_halfway']:.1f}%); {n_pass}/3 resolutions pass the 15% rule. "
            "E2 momentum-budget estimator is reported as a cross-check only (known non-physical "
            "in this implementation, see docs/XVAL_LBM_HORIZONTAL_SURVEY_EMPTY.md)."
        )

    v = {
        "mission_id": 29724,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "C_M": REF,
            "source": "Morison, O'Brien, Johnson & Schaaf (1950); Sarpkaya (1986) -- ideal-fluid "
                       "circular cylinder C_a=1, C_M=1+C_a=2",
        },
        "got": {r["case"]: {"CM_E1_halfway": r.get("CM_E1_halfway"),
                             "CM_E1_area": r.get("CM_E1_area")} for r in rows},
        "rel_error": {r["case"]: {"halfway": (abs(r.get("CM_E1_halfway", 0) - REF) / REF
                                              if r.get("status") == "ok" else None),
                                   "area": (abs(r.get("CM_E1_area", 0) - REF) / REF
                                            if r.get("status") == "ok" else None)} for r in rows},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "C_M (E1, D_halfway)"},
        "pass_rule": "|C_M(E1, D_halfway) - 2.00| / 2.00 <= 15% at the finest resolution AND >=2 of 3 pass",
        "repro_cmd": "PYTHONPATH=src python benchmarks/LBM-OSC-CYL-INERTIA-CM2/run.py --out runs/osc_cyl_cm2",
        "artifacts": [str(out_root / n / "result.json") for n in LADDER]
                     + [str(out_root / n / "cm.json") for n in LADDER]
                      + [str(out_root / "verdict.json")],
        "notes": notes,
    }
    (out_root / "verdict.json").write_text(json.dumps(v, indent=2, sort_keys=True) + "\n")
    print("VERDICT:", verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
