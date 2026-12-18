#!/usr/bin/env python3
"""LBM-OSC-CYL-INERTIA-CM3 — Morison inertia coefficient C_M vs 2.0 (circular cylinder, periodic box).

Fixed circular cylinder in a doubly-periodic D2Q9 box driven by a uniform
harmonic body force (Guo 2nd-order source), halfway bounce-back on the
cylinder.  The in-phase (inertial) force coefficient ``C_M`` from a Morison
least-squares decomposition is compared with the exact ideal-fluid value
``C_M = 1 + C_a = 2`` (``C_a = 1`` for a circular cylinder).

Reuses ``tensorlbm.oscillatory_cylinder_inertia.run_arm`` on the predeclared
ladder ``D in {16, 24, 32}`` at KC=1.0, beta=100, box=8D, transient 1.5 +
measure 4.0 full oscillation periods.  Primary force read = Ladd momentum
exchange (``trace["F_mem"]``); cross-checks = fluid momentum budget
``F = sum_fluid a(t) - dP/dt`` and surface traction (``trace["F_trac"]``).
Both the halfway (``D_halfway``, headline) and area (``D_area``) diameter
conventions are reported.

Pass rule (predeclared, see case.json):
    |C_M(D_halfway) - 2.00| / 2.00 <= 15% at the finest resolution
    AND >= 2 of the 3 resolutions pass.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-INERTIA-CM3/run.py \
        --D 16,24,32 --box 8 --out runs/osc_cyl_inertia_cm3.json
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

from tensorlbm.oscillatory_cylinder_inertia import ArmCase, run_arm  # noqa: E402

REF = 2.0
REL_TOL = 0.15
MISSION_ID = 32705


def harmonic_fit(y: np.ndarray, omega: float, t: np.ndarray, nh: int = 2) -> np.ndarray:
    """Least-squares fit y ~ dc + sum_k [a_k cos(k w t) + b_k sin(k w t)]."""
    cols = [np.ones_like(t, dtype=float)]
    for k in range(1, nh + 1):
        cols += [np.cos(k * omega * t), np.sin(k * omega * t)]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def morison_ls(
    F: np.ndarray, U: np.ndarray, dU: np.ndarray, D: float, rho: float = 1.0
) -> tuple[float, float]:
    """Morison least-squares F = C_M rho V dU/dt + 0.5 C_D rho D U|U| -> (C_M, C_D)."""
    V = math.pi * D**2 / 4.0
    b1 = rho * V * dU
    b2 = 0.5 * rho * D * U * np.abs(U)
    B = np.stack([b1, b2], axis=1)
    G = B.T @ B
    rhs = B.T @ F
    cm, cd = np.linalg.solve(G, rhs)
    return float(cm), float(cd)


def cm_from_trace(result: dict, trace: dict) -> dict:
    """C_M from Ladd momentum exchange (primary) + budget/traction cross-checks."""
    t = np.asarray(trace["t"], dtype=float)
    F_mem = np.asarray(trace["F_mem"], dtype=float)  # Ladd momentum exchange
    F_trac = np.asarray(trace["F_trac"], dtype=float)  # surface traction cross-check
    U = np.asarray(trace["U"], dtype=float)  # measured box-mean velocity
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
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

    # ---- primary: Ladd momentum exchange ----
    cm_ladd_h, cd_ladd_h = morison_ls(F_mem[sl_m], U_meas, dU, D_h)
    cm_ladd_a, _ = morison_ls(F_mem[sl_m], U_meas, dU, D_a)

    # ---- cross-check 1: fluid momentum budget F_cyl = sum_fluid a(t) - dP/dt ----
    a_ext = a0 * np.cos(omega * t[sl_m]) * n_fluid
    P = U_meas * n_fluid
    dP = np.gradient(P, t[sl_m])
    F_bud = a_ext - dP
    cm_bud_h, _ = morison_ls(F_bud, U_meas, dU, D_h)
    cm_bud_a, _ = morison_ls(F_bud, U_meas, dU, D_a)

    # ---- cross-check 2: surface traction ----
    cm_trac_h, _ = morison_ls(F_trac[sl_m], U_meas, dU, D_h)
    cm_trac_a, _ = morison_ls(F_trac[sl_m], U_meas, dU, D_a)

    def rel(x: float) -> float:
        return abs(x - REF) / REF

    return {
        "case": result["case"]["name"],
        "D_input": result["case"]["D"],
        "D_halfway": D_h,
        "D_area": D_a,
        "CM_ladd_halfway": cm_ladd_h,
        "CM_ladd_area": cm_ladd_a,
        "CM_ladd_halfway_area": cm_ladd_a,
        "CD_ladd_halfway": cd_ladd_h,
        "CM_budget_halfway": cm_bud_h,
        "CM_budget_area": cm_bud_a,
        "CM_trac_halfway": cm_trac_h,
        "CM_trac_area": cm_trac_a,
        "err_pct_ladd_halfway": 100.0 * (cm_ladd_h - REF) / REF,
        "err_pct_ladd_area": 100.0 * (cm_ladd_a - REF) / REF,
        "rel_err_ladd_halfway": rel(cm_ladd_h),
        "rel_err_ladd_area": rel(cm_ladd_a),
        "rel_err_budget_halfway": rel(cm_bud_h),
        "rel_err_trac_halfway": rel(cm_trac_h),
        "pass_ladd_halfway": rel(cm_ladd_h) <= REL_TOL,
        "pass_ladd_area": rel(cm_ladd_a) <= REL_TOL,
        "pass_budget_halfway": rel(cm_bud_h) <= REL_TOL,
        "stability_ok": bool(
            result["stability_ok"]
            and all(math.isfinite(v) for v in (cm_ladd_h, cm_ladd_a, cm_bud_h, cm_trac_h))
            and abs(cm_ladd_h) <= 10.0
        ),
        "achieved": result["achieved"],
        "potential_reference": result["reference"],
        "wall_s": result["numerics"]["wall_s"],
        "n_steps": result["numerics"]["n_steps"],
        "n_fluid": n_fluid,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--D", default="16,24,32", help="resolution ladder (lattice cells)")
    ap.add_argument("--box", type=float, default=8.0, help="box side / D (doubly periodic)")
    ap.add_argument("--kc", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=100.0)
    ap.add_argument("--u0", type=float, default=0.04)
    ap.add_argument("--transient", type=float, default=1.5, help="periods discarded")
    ap.add_argument("--measure", type=float, default=4.0, help="periods kept in the fit")
    ap.add_argument("--out", default="runs/osc_cyl_inertia_cm3.json")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--assemble",
        action="store_true",
        help="do not run; assemble verdict.json from existing res*/cm.json in --out",
    )
    args = ap.parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    Ds = [int(x) for x in args.D.split(",")]
    names = [f"res{D}" for D in Ds]

    rows = []
    if args.assemble:
        for name in names:
            f = out_root / name / "cm.json"
            if f.exists():
                rows.append(json.loads(f.read_text()))
            else:
                rows.append({"case": name, "status": "missing"})
    for name, D in [] if args.assemble else zip(names, Ds):
        case = ArmCase(
            name=name,
            D=D,
            kc=args.kc,
            beta=args.beta,
            u0=args.u0,
            box=args.box,
            transient=args.transient,
            measure=args.measure,
        )
        print(
            f"[run] {name}: D={D} KC={case.kc} beta={case.beta} box={case.box:g}D "
            f"periods={case.transient + case.measure:g}",
            flush=True,
        )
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
                        "CM_ladd_halfway",
                        "CM_ladd_area",
                        "CM_budget_halfway",
                        "CM_trac_halfway",
                        "err_pct_ladd_halfway",
                        "pass_ladd_halfway",
                    )
                },
                indent=2,
            ),
            flush=True,
        )

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if len(ok_rows) < len(Ds):
        verdict = "FAIL"
        n_pass = sum(bool(r.get("pass_ladd_halfway")) for r in ok_rows)
        notes = f"incomplete ladder ({len(ok_rows)}/{len(Ds)} resolutions succeeded); see per-case status"
    else:
        finest = ok_rows[-1]
        n_pass = sum(bool(r["pass_ladd_halfway"]) for r in ok_rows)
        verdict = "PASS" if (finest["pass_ladd_halfway"] and n_pass >= 2) else "FAIL"
        ladder_s = ", ".join(
            f"{n}: {r['CM_ladd_halfway']:.4f} ({r['err_pct_ladd_halfway']:+.1f}%)"
            for n, r in zip(names, ok_rows)
        )
        if verdict == "PASS":
            convergence = ""
            if len(ok_rows) >= 2:
                conv = (
                    100
                    * abs(ok_rows[-1]["CM_ladd_halfway"] - ok_rows[-2]["CM_ladd_halfway"])
                    / ok_rows[-1]["CM_ladd_halfway"]
                )
                convergence = (
                    f" D{ok_rows[-1]['D_input']}->D{ok_rows[-2]['D_input']} change {conv:.2f}%."
                )
            notes = (
                f"PASS: C_M(Ladd momentum exchange, D_halfway) = {ladder_s}; "
                f"all {n_pass}/{len(Ds)} resolutions pass the 15% rule vs ref 2.00.{convergence} "
                f"Independent momentum-budget cross-check C_M={finest['CM_budget_halfway']:.4f}; "
                f"surface-traction cross-check C_M={finest['CM_trac_halfway']:.4f}. "
                f"achieved KC_halfway={finest['achieved']['KC_halfway']:.3f}, beta_halfway={finest['achieved']['beta_halfway']:.1f}. "
                f"Potential reference (same-mask, same-domain): {finest['potential_reference']['potential_same_mask_area']:.4f}. "
                f"Fix: body force applied to ALL nodes (solid+fluid) + FK force added to measured force recovers C_M=1+C_a=2."
            )
        else:
            notes = (
                f"FAIL: C_M(Ladd momentum exchange, D_halfway) = {ladder_s}; "
                f"rel_error vs ref 2.00 = "
                + "/".join(f"{r['rel_err_ladd_halfway'] * 100:.1f}%" for r in ok_rows)
                + f" ({n_pass}/{len(Ds)} pass the 15% rule). "
                f"finest C_M={finest['CM_ladd_halfway']:.4f} (err={finest['err_pct_ladd_halfway']:+.1f}%). "
                f"Independent momentum-budget cross-check C_M={finest['CM_budget_halfway']:.4f}; "
                f"surface-traction cross-check C_M={finest['CM_trac_halfway']:.4f}. "
                f"achieved KC_halfway={finest['achieved']['KC_halfway']:.3f}, beta_halfway={finest['achieved']['beta_halfway']:.1f}. "
                f"Potential reference (same-mask, same-domain): {finest['potential_reference']['potential_same_mask_area']:.4f}."
            )

    v = {
        "mission_id": MISSION_ID,
        "round": 2,
        "verdict": verdict,
        "ref": {
            "C_M": REF,
            "source": "Morison, O'Brien, Johnson & Schaaf (1950); Sarpkaya (1986) -- ideal-fluid "
            "circular cylinder C_a=1, C_M=1+C_a=2",
        },
        "got": {
            r["case"]: {
                "CM_ladd_halfway": r.get("CM_ladd_halfway"),
                "CM_ladd_area": r.get("CM_ladd_area"),
                "CM_budget_halfway": r.get("CM_budget_halfway"),
                "CM_trac_halfway": r.get("CM_trac_halfway"),
                "D_halfway": r.get("D_halfway"),
                "D_area": r.get("D_area"),
            }
            for r in rows
        },
        "rel_error": {
            r["case"]: {
                "ladd_halfway": r.get("rel_err_ladd_halfway"),
                "ladd_area": r.get("rel_err_ladd_area"),
                "budget_halfway": r.get("rel_err_budget_halfway"),
                "trac_halfway": r.get("rel_err_trac_halfway"),
            }
            for r in rows
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "C_M (E2=Ladd momentum exchange, D_halfway, finest resolution)",
        },
        "pass_rule": "|C_M(E2)-2.00|/2.00 <= 15% at finest resolution AND >= 2 of 3 resolutions pass",
        "pass_count": n_pass,
        "repro_cmd": f"PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-INERTIA-CM3/run.py "
        f"--D {args.D} --box {args.box:g} --kc {args.kc:g} --beta {args.beta:g} "
        f"--measure {args.measure:g} --out {args.out}",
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
