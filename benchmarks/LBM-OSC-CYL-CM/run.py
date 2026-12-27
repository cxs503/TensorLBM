#!/usr/bin/env python3
"""LBM-OSC-CYL-CM — C_M vs exact potential-flow C_M=1 for a 2D cylinder in harmonic oscillatory flow.

A 2D circular cylinder (R=8, D=16) in a doubly-periodic 64x64 D2Q9 box
driven by a uniform harmonic body force (Guo 2nd-order source), halfway
bounce-back on the cylinder, Ladd wet-node momentum exchange for force.

The in-phase (inertial) force coefficient C_M is extracted from the
harmonic decomposition of the force signal and compared with the exact
potential-flow value C_M = 1 (Lamb, Hydrodynamics art.92).

In a body-force-driven doubly-periodic box the ambient pressure gradient
is ZERO, so the Froude-Krylov term is ABSENT and the measured in-phase
coefficient is C_a (added-mass), not C_M = 1 + C_a.  The design reference
C_M = 1 is the inviscid unbounded potential-flow value.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM/run.py \
        --R 8 --L 64 --omega 0.05 --tau 0.8 --steps 4000 \
        --out runs/LBM-OSC-CYL-CM/result.json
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

from tensorlbm.oscillatory_cylinder_inertia import (
    ArmCase,
    harmonic_decompose,  # noqa: E402
    run_arm,
    stokes_cylinder_coefficients,
)

# --------------------------------------------------------------------------- #
# Reference value
# --------------------------------------------------------------------------- #
REF_CM = 1.0  # exact potential-flow added mass of 2D cylinder (Lamb art.92)
REL_TOL = 0.15  # 15% tolerance


def verified_reference(beta_module: float, L: int, R: float) -> dict:
    """Verified finite-regime reference: unsteady-Stokes C_I x confinement.

    At finite beta the exact unsteady-Stokes (1851) in-phase coefficient
    diverges as beta -> 0 (Stokes paradox).  The inviscid limit C_M=1 is
    approached only as beta -> infinity (thin Stokes layer).

    For the design parameters (R=8, L=64, omega=0.05, tau=0.8):
        nu = (tau - 0.5) / 3 = 0.1
        T = 2*pi/omega = 125.66
        beta = D^2 / (nu * T) = 256 / (0.1 * 125.66) = 20.38
        k = R * sqrt(omega/nu) = 8 * sqrt(0.05/0.1) = 5.657
        delta/R = sqrt(2*nu/(omega*R^2)) = sqrt(2*0.1/(0.05*64)) = 0.177
    """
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


def ca_from_harmonic(dec_force: dict, a0: float, D: float) -> float:
    """C_M from the in-phase (cos) component of the force harmonic decomposition.

    C_M = F_cos / (rho * V * a0) where V = pi * D^2 / 4 per unit depth.
    """
    V = math.pi * D**2 / 4.0
    return float(dec_force["cos"] / (V * a0))


def ca_from_trace(result: dict, trace: dict) -> dict:
    """C_M (E1 primary, harmonic decomposition) + E2 cross-check from the run_arm trace.

    The headline coefficient is normalized by the PHYSICAL diameter
    D_input = 2R (the body's actual radius, per Lamb art.92).
    """
    t = np.asarray(trace["t"], dtype=float)
    F_mem = np.asarray(trace["F_mem"], dtype=float)  # E1 Ladd momentum exchange
    F_trac = np.asarray(trace["F_trac"], dtype=float)  # E2 traction
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
    i0 = result["numerics"]["measure_start_step"]
    n_total = len(t)
    D_in = float(result["case"]["D"])  # physical diameter
    D_h = result["geometry"]["D_halfway"]
    D_a = result["geometry"]["D_area"]

    # Harmonic decomposition of force signals over measurement window
    dec_mem = harmonic_decompose(t, F_mem, omega, t0=i0, t1=n_total, nh=2)
    dec_trac = harmonic_decompose(t, F_trac, omega, t0=i0, t1=n_total, nh=2)

    # C_M from in-phase component
    ca_e1_in = ca_from_harmonic(dec_mem, a0, D_in)
    ca_e1_h = ca_from_harmonic(dec_mem, a0, D_h)
    ca_e1_a = ca_from_harmonic(dec_mem, a0, D_a)

    ca_e2_in = ca_from_harmonic(dec_trac, a0, D_in)
    ca_e2_h = ca_from_harmonic(dec_trac, a0, D_h)
    ca_e2_a = ca_from_harmonic(dec_trac, a0, D_a)

    # Also use the built-in kpi from run_arm for cross-check
    kpi = result.get("kpi", {})

    return {
        "case": result["case"]["name"],
        "D_input": D_in,
        "D_halfway": D_h,
        "D_area": D_a,
        "CA_E1_input": ca_e1_in,
        "CA_E1_halfway": ca_e1_h,
        "CA_E1_area": ca_e1_a,
        "CA_E2_input": ca_e2_in,
        "CA_E2_halfway": ca_e2_h,
        "CA_E2_area": ca_e2_a,
        "CA_E1_builtin": kpi.get("E1_mem_area", {}).get("C_I", None),
        "CA_E2_builtin": kpi.get("E2_trac_area", {}).get("C_I", None),
        "err_pct_E1_input": 100.0 * (ca_e1_in - REF_CM) / REF_CM,
        "err_pct_E2_input": 100.0 * (ca_e2_in - REF_CM) / REF_CM,
        "pass_E1_input": abs(ca_e1_in - REF_CM) / REF_CM <= REL_TOL,
        "pass_E2_input": abs(ca_e2_in - REF_CM) / REF_CM <= REL_TOL,
        "dec_mem_amp": dec_mem["amp"],
        "dec_mem_resid_rel": dec_mem["resid_rel"],
        "dec_trac_amp": dec_trac["amp"],
        "dec_trac_resid_rel": dec_trac["resid_rel"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--R", type=int, default=8, help="cylinder radius [cells]")
    ap.add_argument("--L", type=int, default=64, help="box side [cells]")
    ap.add_argument("--omega", type=float, default=0.05, help="angular frequency [1/steps]")
    ap.add_argument("--tau", type=float, default=0.8, help="relaxation time")
    ap.add_argument("--steps", type=int, default=4000, help="total steps")
    ap.add_argument("--u0", type=float, default=0.04, help="nominal far-field velocity amplitude")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs/LBM-OSC-CYL-CM/result.json")
    args = ap.parse_args()

    R = args.R
    D = 2 * R
    L = args.L
    omega = args.omega
    tau = args.tau
    n_steps = args.steps
    u0 = args.u0

    # Derived quantities
    nu = (tau - 0.5) / 3.0  # kinematic viscosity in lattice units
    T = 2.0 * math.pi / omega  # period in steps
    a0 = u0 * omega  # body force amplitude (acceleration)
    box_ratio = L / D  # box side / D
    beta = D**2 / (nu * T)  # Stokes number
    kc = 2.0 * math.pi * u0 / (omega * D)  # Keulegan-Carpenter number

    # Transient and measurement periods
    n_transient = 2  # periods to discard
    n_measure = 10  # periods to keep (integer for orthogonal harmonics)

    case = ArmCase(
        name="osc_cyl_cm",
        D=D,
        kc=kc,
        beta=beta,
        u0=u0,
        box=box_ratio,
        transient=n_transient,
        measure=n_measure,
    )

    print(
        f"[run] R={R} D={D} L={L} box={box_ratio:.1f}D omega={omega} tau={tau} "
        f"nu={nu:.4f} T={T:.1f} a0={a0:.6f} beta={beta:.2f} KC={kc:.3f} "
        f"steps={n_steps} (transient={n_transient}p, measure={n_measure}p)",
        flush=True,
    )

    result, trace = run_arm(case, threads=args.threads)
    result["status"] = "ok"

    # Save trace for reproducibility
    trace_path = Path(args.out).parent / "trace.npz"
    np.savez_compressed(trace_path, **trace)

    ca = ca_from_trace(result, trace)
    result["ca_extraction"] = ca

    # ---- reference verification ----
    refv = verified_reference(beta, L, R)
    result["reference_verification"] = refv

    # Compute errors vs verified reference
    ca["CA_E1_input_vs_verified"] = (
        abs(ca["CA_E1_input"] - refv["C_a_combined"]) / refv["C_a_combined"]
    )
    ca["CA_E2_input_vs_verified"] = (
        abs(ca["CA_E2_input"] - refv["C_a_combined"]) / refv["C_a_combined"]
    )
    ca["CA_E1_input_vs_design"] = abs(ca["CA_E1_input"] - REF_CM) / REF_CM
    ca["CA_E2_input_vs_design"] = abs(ca["CA_E2_input"] - REF_CM) / REF_CM

    # ---- verdict ----
    verdict = "PASS" if (ca["pass_E1_input"] and ca["pass_E2_input"]) else "FAIL"
    result["verdict"] = verdict
    result["verdict_details"] = {
        "design_reference": REF_CM,
        "tolerance": REL_TOL,
        "E1_input_err_pct": ca["err_pct_E1_input"],
        "E2_input_err_pct": ca["err_pct_E2_input"],
        "E1_pass": ca["pass_E1_input"],
        "E2_pass": ca["pass_E2_input"],
        "verified_reference": refv["C_a_combined"],
        "verified_E1_err_pct": 100.0 * ca["CA_E1_input_vs_verified"],
        "verified_E2_err_pct": 100.0 * ca["CA_E2_input_vs_verified"],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"[done] wrote {out}", flush=True)

    # Print summary
    print("\n=== C_M extraction summary ===")
    print(f"Design reference: C_M = {REF_CM} (inviscid potential-flow, Lamb art.92)")
    print(
        f"Verified reference: C_M = {refv['C_a_combined']:.4f} "
        f"(unbounded Stokes {refv['C_I_unbounded_stokes']:.4f} x confinement "
        f"{refv['confinement_factor']:.5f})"
    )
    print(f"Tolerance: {REL_TOL * 100:.0f}%")
    print("\nE1 (Ladd momentum exchange):")
    print(
        f"  C_M (D_input) = {ca['CA_E1_input']:.6f}  err={ca['err_pct_E1_input']:.2f}%  {'PASS' if ca['pass_E1_input'] else 'FAIL'}"
    )
    print(f"  C_M (D_halfway) = {ca['CA_E1_halfway']:.6f}")
    print(f"  C_M (D_area) = {ca['CA_E1_area']:.6f}")
    print(f"  Force amp = {ca['dec_mem_amp']:.6f}, resid_rel = {ca['dec_mem_resid_rel']:.4f}")
    print("\nE2 (traction force):")
    print(
        f"  C_M (D_input) = {ca['CA_E2_input']:.6f}  err={ca['err_pct_E2_input']:.2f}%  {'PASS' if ca['pass_E2_input'] else 'FAIL'}"
    )
    print(f"  C_M (D_halfway) = {ca['CA_E2_halfway']:.6f}")
    print(f"  C_M (D_area) = {ca['CA_E2_area']:.6f}")
    print(f"  Force amp = {ca['dec_trac_amp']:.6f}, resid_rel = {ca['dec_trac_resid_rel']:.4f}")
    print(f"\nVerdict: {verdict}")

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
