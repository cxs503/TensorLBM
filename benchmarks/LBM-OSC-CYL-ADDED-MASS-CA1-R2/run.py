#!/usr/bin/env python3
"""LBM-OSC-CYL-ADDED-MASS-CA1-R2 — Added-mass coefficient C_a vs 1.0 (ideal fluid).

Refined configuration:
  - Box: 16D (suppresses periodic-image correction)
  - KC: 0.5 (inertia-dominated, drag basis < 5%)
  - Ma: < 0.05 (weakly compressible)
  - Fit window: last 4 periods, transient 2 periods discarded
  - Force estimators: E2 (fluid momentum budget, primary) + E1 (Ladd momentum exchange, cross-check)

Pass rule (predeclared, see case.json):
    |C_a(E2, D_halfway) - 1.00| / 1.00 <= 15% at the finest resolution
    AND >= 2 of the 3 resolutions pass
    AND |C_a(E2) - C_a(E1)| / C_a(E2) < 10% at finest.

Note: For a fixed cylinder in a body-forced periodic fluid, the Froude-Krylov term
is absent (no ambient pressure gradient), so the in-phase force coefficient is
C_a (added-mass), not C_M = 1 + C_a. Reference: Lamb Hydrodynamics art. 92,
Landau & Lifshitz Fluid Mechanics §11.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1-R2/run.py \
        --D 16,24,32 --box 16 --KC 0.5 --out runs/osc_cyl_added_mass_ca1_r2.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]  # repo root (benchmarks/<case>/ -> 2 up)
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import ArmCase, run_arm  # noqa: E402

REF = 1.0  # C_a = 1.0 for ideal fluid (no Froude-Krylov term in body-forced periodic flow)
REL_TOL = 0.15
E1_E2_TOL = 0.10  # 10% spread between E2 and E1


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
    """Morison least-squares F = C_M rho V dU/dt + 0.5 C_D rho D U|U| -> (C_M, C_D).
    
    For body-forced periodic flow (no ambient pressure gradient), C_M = C_a.
    """
    V = math.pi * D_h**2 / 4.0
    b1 = rho * V * dU
    b2 = 0.5 * rho * D_h * U * np.abs(U)
    B = np.stack([b1, b2], axis=1)
    G = B.T @ B
    rhs = B.T @ F
    cm, cd = np.linalg.solve(G, rhs)
    return float(cm), float(cd)


def cm_from_trace(result: dict, trace: dict) -> dict:
    """C_a (E2 primary, Morison LS) + E1 cross-check from the run_arm trace."""
    t = np.asarray(trace["t"], dtype=float)
    F_mem = np.asarray(trace["F_mem"], dtype=float)  # E1 Ladd momentum exchange
    U = np.asarray(trace["U"], dtype=float)  # measured box-mean velocity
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
    F_mem_meas = F_mem[sl_m]

    # ---- E2 fluid momentum budget (primary): F_cyl = sum_fluid a(t) - dP/dt ----
    # P = rho * U * N_fluid (rho = 1); a_ext = a0 cos(w t) * N_fluid
    a_ext = a0 * np.cos(omega * t[sl_m]) * n_fluid
    P = U_meas * n_fluid
    dP = np.gradient(P, t[sl_m])
    F2 = a_ext - dP
    cm_e2_h, cd_e2_h = morison_ls(F2, U_meas, dU, D_h)
    cm_e2_a, _ = morison_ls(F2, U_meas, dU, D_a)

    # ---- E1 Ladd momentum exchange (independent cross-check) ----
    cm_e1_h, cd_e1_h = morison_ls(F_mem_meas, U_meas, dU, D_h)
    cm_e1_a, _ = morison_ls(F_mem_meas, U_meas, dU, D_a)

    return {
        "case": result["case"]["name"],
        "D_input": result["case"]["D"],
        "D_halfway": D_h,
        "D_area": D_a,
        "CM_E2_halfway": cm_e2_h,
        "CD_E2_halfway": cd_e2_h,
        "CM_E2_area": cm_e2_a,
        "CM_E1_halfway": cm_e1_h,
        "CD_E1_halfway": cd_e1_h,
        "CM_E1_area": cm_e1_a,
        "err_pct_E2_halfway": 100.0 * (cm_e2_h - REF) / REF,
        "err_pct_E2_area": 100.0 * (cm_e2_a - REF) / REF,
        "err_pct_E1_halfway": 100.0 * (cm_e1_h - REF) / REF,
        "pass_E2_halfway": abs(cm_e2_h - REF) / REF <= REL_TOL,
        "pass_E2_area": abs(cm_e2_a - REF) / REF <= REL_TOL,
        "pass_E1_halfway": abs(cm_e1_h - REF) / REF <= REL_TOL,
        "e1_e2_spread": abs(cm_e1_h - cm_e2_h) / abs(cm_e2_h) if cm_e2_h != 0 else float("inf"),
        "pass_e1_e2_spread": abs(cm_e1_h - cm_e2_h) / abs(cm_e2_h) < E1_E2_TOL if cm_e2_h != 0 else False,
        "stability_ok": bool(result["stability_ok"]),
        "wall_s": result["numerics"]["wall_s"],
        "n_steps": result["numerics"]["n_steps"],
        "n_fluid": n_fluid,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--D", default="16,24,32", help="resolution ladder (lattice cells)")
    ap.add_argument("--box", type=float, default=16.0, help="box side / D (doubly periodic)")
    ap.add_argument("--KC", type=float, default=0.5, help="Keulegan-Carpenter number")
    ap.add_argument("--u0", type=float, default=0.02, help="nominal far-field velocity amplitude")
    ap.add_argument("--transient", type=float, default=2.0, help="periods discarded")
    ap.add_argument("--measure", type=float, default=4.0, help="periods kept")
    ap.add_argument("--out", default="benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1-R2/runs/osc_cyl_added_mass_ca1_r2.json")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--mission-id", type=int, default=34919, help="mission id for verdict.json")
    ap.add_argument("--round", type=int, default=2, help="benchmark round for verdict.json")
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    Ds = [int(x) for x in args.D.split(",")]
    names = [f"res{D}" for D in Ds]  # res16 / res24 / res32 (finest = last)

    rows = []
    for name, D in zip(names, Ds):
        case = ArmCase(
            name=name,
            D=D,
            kc=args.KC,
            beta=100.0,
            u0=args.u0,
            box=args.box,
            transient=args.transient,
            measure=args.measure,
        )
        print(f"[run] {name}: D={D} KC={case.kc} beta={case.beta} box={case.box}D u0={case.u0}", flush=True)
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
        print(
            json.dumps(
                {
                    k: cm.get(k)
                    for k in (
                        "status",
                        "CM_E2_halfway",
                        "CM_E2_area",
                        "CM_E1_halfway",
                        "err_pct_E2_halfway",
                        "err_pct_E1_halfway",
                        "e1_e2_spread",
                        "pass_E2_halfway",
                        "pass_E1_halfway",
                        "pass_e1_e2_spread",
                    )
                },
                indent=2,
            ),
            flush=True,
        )

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if len(ok_rows) < 3:
        verdict = "FAIL"
        notes = "incomplete ladder (fewer than 3 successful resolutions); see per-case status"
    else:
        finest = ok_rows[-1]
        n_pass = sum(r["pass_E2_halfway"] for r in ok_rows)
        e1_e2_ok = finest.get("pass_e1_e2_spread", False)
        pass_e2 = finest["pass_E2_halfway"]
        verdict = "PASS" if (pass_e2 and n_pass >= 2 and e1_e2_ok) else "FAIL"
        notes = (
            f"finest ({names[-1]}) |C_a(E2)-1|/1 = {abs(finest['CM_E2_halfway'] - REF) / REF:.4f} "
            f"({finest['err_pct_E2_halfway']:.1f}%); {n_pass}/3 resolutions pass the 15% rule "
            f"(E2 primary). E1/E2 spread {finest['e1_e2_spread']:.4f} "
            f"(pass < {E1_E2_TOL}: {e1_e2_ok})."
        )

    v = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "ref": {
            "C_a": REF,
            "source": "Lamb, H. 'Hydrodynamics' 6th ed. art. 92; Landau & Lifshitz 'Fluid Mechanics' §11 -- "
            "ideal-fluid circular cylindrical body C_a=1 (no Froude-Krylov term in body-forced periodic flow)",
        },
        "got": {
            r["case"]: {
                "CM_E2_halfway": r.get("CM_E2_halfway"),
                "CM_E2_area": r.get("CM_E2_area"),
                "CM_E1_halfway": r.get("CM_E1_halfway"),
                "e1_e2_spread": r.get("e1_e2_spread"),
            }
            for r in rows
        },
        "rel_error": {
            r["case"]: {
                "E2_halfway": (
                    abs(r.get("CM_E2_halfway", 0) - REF) / REF if r.get("status") == "ok" else None
                ),
                "E2_area": (
                    abs(r.get("CM_E2_area", 0) - REF) / REF if r.get("status") == "ok" else None
                ),
                "E1_halfway": (
                    abs(r.get("CM_E1_halfway", 0) - REF) / REF if r.get("status") == "ok" else None
                ),
            }
            for r in rows
        },
        "tolerance": {"rel_tol": REL_TOL, "quantity": "C_a (E2, D_halfway)"},
        "pass_rule": "|C_a(E2, D_halfway) - 1.00| / 1.00 <= 15% at the finest resolution AND >=2 of 3 pass; |E2-E1|/E2 < 10% at finest.",
        "repro_cmd": f"PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1-R2/run.py "
        f"--D {args.D} --box {args.box} --KC {args.KC} --out {args.out}",
        "artifacts": [str(out_root / n / "result.json") for n in names]
        + [str(out_root / n / "cm.json") for n in names]
        + [str(out_root / "verdict.json")],
        "notes": notes,
    }
    (out_root / "verdict.json").write_text(json.dumps(v, indent=2, sort_keys=True) + "\n")
    print("VERDICT:", verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
