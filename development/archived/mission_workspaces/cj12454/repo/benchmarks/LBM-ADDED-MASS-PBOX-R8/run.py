#!/usr/bin/env python3
"""LBM-ADDED-MASS-PBOX-R8 — Added-mass coefficient C_a vs inviscid C_a=1.

Fixed circular cylinder (R=8, D=16) in a doubly-periodic 128x128 D2Q9 box
(L/R=16, box=8D) driven by a uniform harmonic body force (Guo 2nd-order
source), halfway bounce-back on the cylinder.  The in-phase (inertial) force
coefficient C_a from a Morison least-squares decomposition is compared with
the exact ideal-fluid value C_a = 1 (Lamb, Hydrodynamics art.92).

In a body-force-driven doubly-periodic box the ambient pressure gradient is
ZERO, so the Froude-Krylov term is ABSENT and the measured in-phase
coefficient is C_a (not C_M = 1 + C_a).  This is the key physics insight from
the prior missions (31052 R2 / 31689 R3).

Reuses tensorlbm.oscillatory_cylinder_inertia.run_arm with D=16, box=8D=128,
KC=1 (inertia-dominated), and computes C_a by Morison least-squares on the
E2 fluid-momentum-budget trace (primary) with the E1 Ladd momentum-exchange
force as an independent cross-check.

Pass rule (predeclared, see case.json):
    |C_a(E2, D_halfway) - 1.00| / 1.00 <= 15%

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-ADDED-MASS-PBOX-R8/run.py \
        --R 8 --L 128 --steps 5000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import ArmCase, run_arm  # noqa: E402

REF_CA = 1.0
REL_TOL = 0.15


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
    """Morison least-squares F = C_a rho V dU/dt + 0.5 C_D rho D U|U| -> (C_a, C_D).

    In a body-force-driven box the Froude-Krylov term is absent, so the
    in-phase coefficient is C_a (not C_M = 1 + C_a).
    """
    V = math.pi * D_h**2 / 4.0
    b1 = rho * V * dU
    b2 = 0.5 * rho * D_h * U * np.abs(U)
    B = np.stack([b1, b2], axis=1)
    G = B.T @ B
    rhs = B.T @ F
    ca, cd = np.linalg.solve(G, rhs)
    return float(ca), float(cd)


def ca_from_trace(result: dict, trace: dict) -> dict:
    """C_a (E2 primary, Morison LS) + E1 cross-check from the run_arm trace."""
    t = np.asarray(trace["t"], dtype=float)
    F_mem = np.asarray(trace["F_mem"], dtype=float)  # E1 Ladd momentum exchange
    U = np.asarray(trace["U"], dtype=float)  # measured box-mean velocity
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
    i0 = result["numerics"]["measure_start_step"]
    D_h = result["geometry"]["D_halfway"]
    D_a = result["geometry"]["D_area"]
    n_fluid = result["numerics"]["n_fluid"]

    sl = slice(i0, None)
    sl_m = slice(i0, len(t) - 1)  # drop last sample (central difference is NaN there)

    # Safety check: ensure we have enough samples
    if len(t[sl]) < 10:
        raise ValueError(f"Not enough measurement samples: {len(t[sl])}")

    coef = harmonic_fit(U[sl], omega, t[sl], nh=2)
    u_cos, u_sin = coef[1], coef[2]
    dU = -omega * u_cos * np.sin(omega * t[sl_m]) + omega * u_sin * np.cos(omega * t[sl_m])
    U_meas = U[sl_m]
    F_mem_meas = F_mem[sl_m]

    # ---- E2 fluid momentum budget (primary): F_cyl = sum_fluid a(t) - dP/dt ----
    # Use actual density sum (rho_sum) instead of n_fluid for correct momentum budget
    rho_sum = np.asarray(trace.get("rho_sum", [n_fluid] * len(t)))
    a_ext = a0 * np.cos(omega * t[sl_m]) * rho_sum[sl_m]
    P = U_meas * rho_sum[sl_m]

    # Safe gradient calculation with fallback
    try:
        dP = np.gradient(P, t[sl_m])
    except Exception:
        # Fallback to simple difference if gradient fails
        dP = np.diff(P) / np.diff(t[sl_m])
        # Adjust lengths to match
        dU = dU[:-1]
        U_meas = U_meas[:-1]
        F_mem_meas = F_mem_meas[:-1]

    F2 = a_ext - dP
    ca_e2_h, cd_e2_h = morison_ls(F2, U_meas, dU, D_h)
    ca_e2_a, _ = morison_ls(F2, U_meas, dU, D_a)

    # ---- E1 Ladd momentum exchange (independent cross-check) ----
    ca_e1_h, cd_e1_h = morison_ls(F_mem_meas, U_meas, dU, D_h)
    ca_e1_a, _ = morison_ls(F_mem_meas, U_meas, dU, D_a)

    return {
        "case": result["case"]["name"],
        "D_input": result["case"]["D"],
        "D_halfway": D_h,
        "D_area": D_a,
        "CA_E2_halfway": ca_e2_h,
        "CD_E2_halfway": cd_e2_h,
        "CA_E2_area": ca_e2_a,
        "CA_E1_halfway": ca_e1_h,
        "CD_E1_halfway": cd_e1_h,
        "CA_E1_area": ca_e1_a,
        "err_pct_E2_halfway": 100.0 * (ca_e2_h - REF_CA) / REF_CA,
        "err_pct_E2_area": 100.0 * (ca_e2_a - REF_CA) / REF_CA,
        "err_pct_E1_halfway": 100.0 * (ca_e1_h - REF_CA) / REF_CA,
        "pass_E2_halfway": abs(ca_e2_h - REF_CA) / REF_CA <= REL_TOL,
        "pass_E2_area": abs(ca_e2_a - REF_CA) / REF_CA <= REL_TOL,
        "pass_E1_halfway": abs(ca_e1_h - REF_CA) / REF_CA <= REL_TOL,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--R", type=int, default=8, help="cylinder radius [cells]")
    ap.add_argument("--L", type=int, default=128, help="box side [cells]")
    ap.add_argument("--steps", type=int, default=5000, help="total steps")
    ap.add_argument("--kc", type=float, default=1.0, help="Keulegan-Carpenter number")
    ap.add_argument("--beta", type=float, default=100.0, help="Stokes number D^2/(nu T)")
    ap.add_argument("--u0", type=float, default=0.04, help="nominal far-field velocity amplitude")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs/added_mass_r8.json")
    args = ap.parse_args()

    D = 2 * args.R
    box = args.L / D
    T = args.kc * D / args.u0
    total_periods = args.steps / T
    transient = 1.5
    measure = total_periods - transient

    case = ArmCase(
        name="pbox_r8",
        D=D,
        kc=args.kc,
        beta=args.beta,
        u0=args.u0,
        box=box,
        transient=transient,
        measure=measure,
    )

    print(
        f"[run] D={D} box={box:.1f}D ({args.L}x{args.L}) KC={args.kc} beta={args.beta} "
        f"u0={args.u0} T={T:.0f} steps={args.steps} (transient={transient}, measure={measure:.2f})",
        flush=True,
    )

    result, trace = run_arm(case, threads=args.threads)
    result["status"] = "ok"

    ca = ca_from_trace(result, trace)
    result["ca_extraction"] = ca

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"[done] wrote {out}", flush=True)

    # Print summary
    print("\n=== C_a extraction summary ===")
    print(f"Reference: C_a = {REF_CA} (inviscid, Lamb art.92)")
    print(f"Tolerance: {REL_TOL * 100:.1f}%")
    print(
        f"D_input = {ca['D_input']}, D_halfway = {ca['D_halfway']:.2f}, D_area = {ca['D_area']:.2f}"
    )
    print(
        f"C_a (E2, D_halfway) = {ca['CA_E2_halfway']:.4f}  err = {ca['err_pct_E2_halfway']:+.2f}%  "
        f"{'PASS' if ca['pass_E2_halfway'] else 'FAIL'}"
    )
    print(
        f"C_a (E2, D_area)    = {ca['CA_E2_area']:.4f}  err = {ca['err_pct_E2_area']:+.2f}%  "
        f"{'PASS' if ca['pass_E2_area'] else 'FAIL'}"
    )
    print(
        f"C_a (E1, D_halfway) = {ca['CA_E1_halfway']:.4f}  err = {ca['err_pct_E1_halfway']:+.2f}%  "
        f"{'PASS' if ca['pass_E1_halfway'] else 'FAIL'}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
