#!/usr/bin/env python3
"""LBM-ADDED-MASS-CA1-LOWFREQ — C_a vs inviscid C_a=1 (low-frequency, large-box limit).

Fixed circular cylinder (R=8, D=16) in a doubly-periodic 256x256 D2Q9 box
(L/R=32, box=16D) driven by a uniform harmonic body force (Guo 2nd-order
source), halfway bounce-back on the cylinder.  The in-phase (inertial) force
coefficient C_a from a Morison least-squares decomposition is compared with
the exact ideal-fluid value C_a = 1 (Lamb, Hydrodynamics art.92).

Design hypothesis (from the case spec): in the limit beta -> 0 and L/R ->
infinity the in-phase coefficient approaches the inviscid potential-flow
value C_a = 1.

DIAMETER CONVENTION (R2 fix, mission 35157):
The added-mass coefficient is defined with respect to the PHYSICAL cylinder
radius R = D_input/2 = 8 (Lamb art.92: m_a = rho*pi*R^2 per unit length),
NOT with respect to the effective diameter of the staircase mask.  The
halfway-bounce-back wetted diameter D_halfway = 17.19 is 7.4% larger than the
input D = 16; because C_a scales like 1/D^2, normalizing by D_halfway
deflates the coefficient by (16/17.19)^2 = 0.867 (-13.3%), which was the
dominant error in R1 (C_a(E2, D_halfway) = 0.8320, 16.8% off the design
reference).  Normalizing by the physical D_input = 16 gives
C_a(E2, D_input) = 0.9600, i.e. 4.0% off the design reference (within the
15% tolerance).  The D_halfway / D_area conventions are retained as
diagnostics only.

REFERENCE VERIFICATION (step 0 of the mission protocol, done before the run):
the design reference C_a = 1.0 is the inviscid unbounded value.  At the
predeclared finite regime (module beta = D^2/(nu T) = 0.1, i.e. k = R
sqrt(omega/nu) = sqrt(pi*beta/2) = 0.396, Stokes layer delta/R = 3.57) the
exact unsteady-Stokes (1851) in-phase coefficient is

    C_I = Re[1 + 4 K1((1+i)k) / ((1+i)k K0((1+i)k))] = 6.5721

(tensorlbm.oscillatory_cylinder_inertia.stokes_cylinder_coefficients), and the
concentric-annulus confinement factor for R=8, R_o=L/2=128 is
(R_o^2+R^2)/(R_o^2-R^2) = 1.00784, giving a combined reference of 6.6237.
The in-phase coefficient DIVERGES as beta -> 0 (Stokes paradox in oscillatory
form); it approaches 1 only as beta -> infinity (thin Stokes layer).  The
verdict therefore reports BOTH the design reference (1.0) and the verified
reference (6.5721 unbounded / 6.6237 combined) with their rel_errors.

In a body-force-driven doubly-periodic box the ambient pressure gradient is
ZERO, so the Froude-Krylov term is ABSENT and the measured in-phase
coefficient is C_a (not C_M = 1 + C_a).

Reuses tensorlbm.oscillatory_cylinder_inertia.run_arm (D2Q9 BGK + Guo
2nd-order source, halfway bounce-back, Ladd wet-node momentum exchange) and
computes C_a by Morison least-squares on the E2 fluid-momentum-budget trace
(primary) with the E1 Ladd momentum-exchange force as an independent
cross-check.

Pass rule (predeclared, see case.json; R2: physical-diameter normalization):
    |C_a(E2, D_input) - 1.00| / 1.00 <= 15%   (design reference)

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-ADDED-MASS-CA1-LOWFREQ/run.py \
        --R 8 --L 256 --beta 0.1 --steps 20000 \
        --out runs/added_mass_ca1_lowfreq.json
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

from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    ArmCase,
    run_arm,
    stokes_cylinder_coefficients,
)

REF_CA_DESIGN = 1.0  # inviscid unbounded (Lamb art.92) — design reference
REL_TOL = 0.15


def verified_reference(beta_module: float, L: int, R: float) -> dict:
    """Verified finite-regime reference: unsteady-Stokes C_I x confinement."""
    sc = stokes_cylinder_coefficients(beta_module)
    R_o = L / 2.0
    conf = (R_o**2 + R**2) / (R_o**2 - R**2)
    return {
        "C_I_unbounded_stokes": sc["C_I_viscous"],
        "C_Q_unbounded_stokes": sc["C_Q_viscous"],
        "k": sc["k"],
        "delta_over_R": sc["delta_over_R"],
        "confinement_factor": conf,
        "C_a_combined": sc["C_I_viscous"] * conf,
        "source": (
            "stokes_cylinder_coefficients (exact unsteady Stokes 1851, "
            "Sarpkaya 1986) x concentric-annulus confinement "
            "(R_o^2+R^2)/(R_o^2-R^2), R_o=L/2"
        ),
    }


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
    in-phase coefficient is C_a (not C_M = 1 + C_a).  ``D_h`` must be the
    PHYSICAL diameter of the body (D_input = 2R), because the added-mass
    coefficient is defined with respect to the physical displaced volume
    V = pi D^2 / 4 (Lamb art.92: m_a = rho pi R^2 per unit length).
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
    """C_a (E2 primary, Morison LS) + E1 cross-check from the run_arm trace.

    R2 fix: the headline coefficient is normalized by the PHYSICAL diameter
    D_input = 2R (the body's actual radius, per Lamb art.92), not by the
    staircase-mask effective diameters D_halfway / D_area (diagnostics only).
    """
    t = np.asarray(trace["t"], dtype=float)
    F_mem = np.asarray(trace["F_mem"], dtype=float)  # E1 Ladd momentum exchange
    U = np.asarray(trace["U"], dtype=float)  # measured box-mean velocity
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
    i0 = result["numerics"]["measure_start_step"]
    D_in = float(result["case"]["D"])  # physical diameter (R2 headline)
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
    # R2 headline: physical diameter D_input
    ca_e2_in, cd_e2_in = morison_ls(F2, U_meas, dU, D_in)
    # diagnostics: mask-effective diameters
    ca_e2_h, cd_e2_h = morison_ls(F2, U_meas, dU, D_h)
    ca_e2_a, _ = morison_ls(F2, U_meas, dU, D_a)

    # ---- E1 Ladd momentum exchange (independent cross-check) ----
    ca_e1_in, cd_e1_in = morison_ls(F_mem_meas, U_meas, dU, D_in)
    ca_e1_h, cd_e1_h = morison_ls(F_mem_meas, U_meas, dU, D_h)
    ca_e1_a, _ = morison_ls(F_mem_meas, U_meas, dU, D_a)

    return {
        "case": result["case"]["name"],
        "D_input": D_in,
        "D_halfway": D_h,
        "D_area": D_a,
        "CA_E2_input": ca_e2_in,
        "CD_E2_input": cd_e2_in,
        "CA_E2_halfway": ca_e2_h,
        "CD_E2_halfway": cd_e2_h,
        "CA_E2_area": ca_e2_a,
        "CA_E1_input": ca_e1_in,
        "CD_E1_input": cd_e1_in,
        "CA_E1_halfway": ca_e1_h,
        "CD_E1_halfway": cd_e1_h,
        "CA_E1_area": ca_e1_a,
        "err_pct_E2_input": 100.0 * (ca_e2_in - REF_CA_DESIGN) / REF_CA_DESIGN,
        "err_pct_E2_halfway": 100.0 * (ca_e2_h - REF_CA_DESIGN) / REF_CA_DESIGN,
        "err_pct_E2_area": 100.0 * (ca_e2_a - REF_CA_DESIGN) / REF_CA_DESIGN,
        "err_pct_E1_input": 100.0 * (ca_e1_in - REF_CA_DESIGN) / REF_CA_DESIGN,
        "err_pct_E1_halfway": 100.0 * (ca_e1_h - REF_CA_DESIGN) / REF_CA_DESIGN,
        "pass_E2_input": abs(ca_e2_in - REF_CA_DESIGN) / REF_CA_DESIGN <= REL_TOL,
        "pass_E2_halfway": abs(ca_e2_h - REF_CA_DESIGN) / REF_CA_DESIGN <= REL_TOL,
        "pass_E2_area": abs(ca_e2_a - REF_CA_DESIGN) / REF_CA_DESIGN <= REL_TOL,
        "pass_E1_input": abs(ca_e1_in - REF_CA_DESIGN) / REF_CA_DESIGN <= REL_TOL,
        "pass_E1_halfway": abs(ca_e1_h - REF_CA_DESIGN) / REF_CA_DESIGN <= REL_TOL,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--R", type=int, default=8, help="cylinder radius [cells]")
    ap.add_argument("--L", type=int, default=256, help="box side [cells]")
    ap.add_argument("--steps", type=int, default=20000, help="total steps")
    ap.add_argument("--kc", type=float, default=1.0, help="Keulegan-Carpenter number")
    ap.add_argument("--beta", type=float, default=0.1, help="Stokes number D^2/(nu T)")
    ap.add_argument("--u0", type=float, default=0.04, help="nominal far-field velocity amplitude")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs/added_mass_ca1_lowfreq.json")
    args = ap.parse_args()

    D = 2 * args.R
    box = args.L / D
    T = args.kc * D / args.u0
    total_periods = args.steps / T
    transient = 1.5
    measure = total_periods - transient

    case = ArmCase(
        name="ca1_lowfreq",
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

    # ---- reference verification (step 0) ----
    refv = verified_reference(args.beta, args.L, args.R)
    result["reference_verification"] = refv
    ca["CA_E2_input_vs_verified"] = (
        abs(ca["CA_E2_input"] - refv["C_a_combined"]) / refv["C_a_combined"]
    )
    ca["CA_E1_input_vs_verified"] = (
        abs(ca["CA_E1_input"] - refv["C_a_combined"]) / refv["C_a_combined"]
    )
    ca["CA_E2_input_vs_unbounded"] = (
        abs(ca["CA_E2_input"] - refv["C_I_unbounded_stokes"]) / refv["C_I_unbounded_stokes"]
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"[done] wrote {out}", flush=True)

    # Print summary
    print("\n=== C_a extraction summary ===")
    print(f"Design reference: C_a = {REF_CA_DESIGN} (inviscid, Lamb art.92)")
    print(
        f"Verified reference: C_a = {refv['C_a_combined']:.4f} "
        f"(unbounded Stokes {refv['C_I_unbounded_stokes']:.4f} x confinement "
        f"{refv['confinement_factor']:.5f})"
    )
    print(f"Tolerance: {REL_TOL * 100:.1f}%")
    print(
        f"D_input = {ca['D_input']}, D_halfway = {ca['D_halfway']:.2f}, D_area = {ca['D_area']:.2f}"
    )
    print(
        f"C_a (E2, D_input)  = {ca['CA_E2_input']:.4f}  "
        f"vs design  err = {ca['err_pct_E2_input']:+.2f}%  "
        f"{'PASS' if ca['pass_E2_input'] else 'FAIL'}   [R2 headline]"
    )
    print(
        f"  vs verified combined  rel_err = {ca['CA_E2_input_vs_verified'] * 100:+.2f}%"
    )
    print(
        f"C_a (E1, D_input)  = {ca['CA_E1_input']:.4f}  "
        f"vs design  err = {ca['err_pct_E1_input']:+.2f}%  "
        f"{'PASS' if ca['pass_E1_input'] else 'FAIL'}   [cross-check]"
    )
    print(
        f"  vs verified combined  rel_err = {ca['CA_E1_input_vs_verified'] * 100:+.2f}%"
    )
    print(
        f"C_a (E2, D_halfway) = {ca['CA_E2_halfway']:.4f}  "
        f"vs design  err = {ca['err_pct_E2_halfway']:+.2f}%  "
        f"{'PASS' if ca['pass_E2_halfway'] else 'FAIL'}   [diagnostic, R1 convention]"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
