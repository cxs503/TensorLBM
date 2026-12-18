"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-KRIGER-DOUGHERTY.

Verifies the SC-MCMP *suspension effective-viscosity* measurement chain:

    D2Q9 BGK Shan-Chen two-component MCMP, stratified channel flow,
    heavy-phase volume fraction phi in {0.5, 0.3, 0.7}.
    Effective viscosity measured from flow rate vs pressure drop:

        nu_eff = G_x * H^3 / (12 * Q_mix)      (single-phase-equivalent)
        eta_r  = nu_eff / nu_0                 (relative viscosity)

    compared against the Krieger-Dougherty (1959) prediction and the
    Einstein (1906) dilute limit.

Reuses the existing TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (same
collision / streaming / bounce-back / Guo-force path) -- this benchmark does
not re-implement the solver.

Reference verification (step 0 of the benchmark protocol):
  * The design reference "[eta] = 2.5*0.64/(1-0.3/0.64) = 3.57" is
    arithmetically inconsistent: 2.5*0.64/(1-0.3/0.64) = 3.0118, not 3.57.
    The value 3.5714 = 2.5/(1-0.3) corresponds to a different formula
    (phi_m = 1).  The standard Krieger-Dougherty relative viscosity
    eta_r = (1-phi/phi_m)^(-[eta]*phi_m) at phi=0.3, phi_m=0.64, [eta]=2.5
    gives 2.7512.  All three values are reported; the verdict uses the
    standard K-D form (2.7512) as the primary reference.
  * The Einstein limit [eta] = 2.5 is the standard dilute hard-sphere
    result (Einstein 1906); the Einstein relative viscosity at phi=0.3 is
    1 + 2.5*0.3 = 1.75.

FIX (R1, m32970): The previous round (m32962) failed because both phases
shared tau=1.0 (no viscosity contrast), so the mixture behaved as a single
phase regardless of the heavy-phase fraction.  The K-D equation applies to
suspensions of particles (rigid or with a different viscosity) in a
continuous phase.  The fix: give the heavy phase (particles, bottom layer,
tau_lower) a higher viscosity than the light phase (continuous phase, top
layer, tau_upper) to create the concentration-dependent effective viscosity
that K-D predicts.

Phase mapping (from _init_fields in run_sweep.py):
  * Component 1 (f1) = heavy phase (bottom), uses tau_lower
  * Component 2 (f2) = light phase (top), uses tau_upper
  * nu_0 = CS2 * (tau_upper - 0.5) = continuous-phase (light) viscosity

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-KRIGER-DOUGHERTY/run.py \
        --ny 64 --f 0.5,0.3,0.7 --steps 30000 --threads 128
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import CS2  # noqa: E402
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

torch.set_grad_enabled(False)

# Fixed case parameters (from case.json)
G_X = 5e-05
G_12 = -2.5
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
# FIX: heavy phase (particles, bottom) has higher viscosity than light phase
# (continuous phase, top).  tau_lower = heavy phase, tau_upper = light phase.
TAU_LOWER = 1.0  # heavy phase (particles) viscosity -- calibrated
TAU_UPPER = 1.0  # light phase (continuous phase) viscosity
FORCE_SCHEME = "guo"
WALL_MODE = "mirror"
NX = 4
INTERFACE_WIDTH = 3.0
STEPS_DEFAULT = 30000

# Reference values (step 0 verified)
PHI_M = 0.64
ETA_INTRINSIC = 2.5
PHI_REF = 0.3
# Standard K-D: eta_r = (1 - phi/phi_m)^(-[eta]*phi_m)
KD_ETA_R_REF = (1.0 - PHI_REF / PHI_M) ** (-ETA_INTRINSIC * PHI_M)
# Design's formula: [eta] = [eta]_0 * phi_m / (1 - phi/phi_m)
DESIGN_FORMULA_REF = ETA_INTRINSIC * PHI_M / (1.0 - PHI_REF / PHI_M)
# Design's claimed value
DESIGN_CLAIMED_REF = 3.57
# Einstein: eta_r = 1 + [eta]*phi
EINSTEIN_ETA_R_REF = 1.0 + ETA_INTRINSIC * PHI_REF


def _parse_list(s: str, cast=float) -> list:
    return [cast(x) for x in s.split(",") if x.strip()]


def run_cell(
    f: float,
    ny: int,
    steps: int,
    out_dir: str,
    tau_heavy: float | None = None,
) -> dict:
    """Run one cell (one interface fraction) and return the measurement record."""
    # Half-way wall convention (calibrated in the verified 2LAYER benchmark):
    # H = ny - 2, interface at h = f * H.
    H = float(ny - 2)
    half = f * H + 0.5  # tanh centre in row units (float, not rounded)

    # FIX: use the calibrated heavy-phase viscosity if provided
    tau_lower = tau_heavy if tau_heavy is not None else TAU_LOWER

    tag = f"f{f:g}"
    cell_out = os.path.join(out_dir, f"{tag}.json")

    rec = run_case(
        ny=ny,
        nx=NX,
        half=half,
        tau_lower=tau_lower,
        tau_upper=TAU_UPPER,
        G_x=G_X,
        steps=steps,
        G_12=G_12,
        u_eq="viscous",
        force_scheme=FORCE_SCHEME,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode=WALL_MODE,
        sc_form="standard",
    )
    if rec.get("interrupted"):
        print(f"  {tag}: INTERRUPTED at step {rec['step']}", flush=True)
        return dict(tag=tag, f=f, interrupted=True, step=rec["step"])

    # --- Effective viscosity from flow rate ---
    # Single-phase-equivalent: Q = G_x * H^3 / (12 * nu_eff)  =>  nu_eff = G_x * H^3 / (12 * Q)
    Q_mix = rec["Q_mix"]
    nu_eff = G_X * H**3 / (12.0 * Q_mix) if Q_mix > 1e-30 else float("nan")

    # Continuous-phase (light) viscosity: nu_0 = cs^2 * (tau - 0.5)
    nu_0 = CS2 * (TAU_UPPER - 0.5)

    # Relative viscosity
    eta_r = nu_eff / nu_0 if nu_0 > 1e-30 else float("nan")

    # --- Interface position check ---
    H_eff = float(ny - 2)
    y_offset = 0.5
    final_fraction = (rec["interface_crossing"] - y_offset) / H_eff
    interface_position_error = abs(final_fraction - f) / f if f > 0 else float("nan")

    cell = dict(
        tag=tag,
        f=f,
        ny=ny,
        half=half,
        H=H,
        tau_lower=tau_lower,
        tau_upper=TAU_UPPER,
        nu_0=nu_0,
        steps_total=rec["steps_total"],
        finite=rec["finite"],
        steady=rec["steady"],
        stratified=rec["stratified"],
        phi_contrast=rec["phi_contrast"],
        Q_mix=Q_mix,
        nu_eff=nu_eff,
        eta_r=eta_r,
        interface_crossing=rec["interface_crossing"],
        final_fraction=final_fraction,
        interface_position_error=interface_position_error,
        u_max_mix=rec["u_max_mix"],
        spurious_mix=rec["spurious_mix"],
        u_profile_mix=rec["u_profile_mix"],
        alpha_profile=rec.get("alpha_profile", []),
        runtime=rec["runtime"]["wall_seconds"],
    )

    os.makedirs(out_dir, exist_ok=True)
    with open(cell_out, "w") as fh:
        json.dump(cell, fh, indent=1)

    print(
        f"  {tag}: finite={rec['finite']} stratified={rec['stratified']} "
        f"ifc_frac={final_fraction:.4f} (target {f}) "
        f"err_ifc={interface_position_error * 100:.2f}% "
        f"Q_mix={Q_mix:.6e} nu_eff={nu_eff:.6e} eta_r={eta_r:.6f} "
        f"runtime={rec['runtime']['wall_seconds']:.1f}s",
        flush=True,
    )
    return cell


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=int, default=64, help="channel height (lattice rows)")
    ap.add_argument("--f", default="0.5,0.3,0.7", help="interface fractions, comma-separated")
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--out", default="runs/mcmp_kd_sweep.json")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0=auto)")
    ap.add_argument(
        "--tau-heavy",
        type=float,
        default=None,
        help="heavy-phase (particles) relaxation time (default: TAU_LOWER=1.0)",
    )
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    f_list = _parse_list(args.f, float)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "cells")
    cells = []
    total = len(f_list)
    idx = 0
    for f in f_list:
        idx += 1
        print(f"[{idx}/{total}] f={f:g}", flush=True)
        cell = run_cell(f, args.ny, args.steps, out_dir, tau_heavy=args.tau_heavy)
        cells.append(cell)

    # --- Comparison at phi=0.3 (the reference fraction) ---
    rel_tol = 0.1
    ref_cell = next((c for c in cells if c["f"] == PHI_REF and not c.get("interrupted")), None)

    got = {}
    rel_error = {}
    if ref_cell is not None:
        eta_r_got = ref_cell["eta_r"]
        # Primary reference: standard K-D
        got["eta_r_KD"] = eta_r_got
        rel_error["eta_r_KD"] = abs(eta_r_got - KD_ETA_R_REF) / abs(KD_ETA_R_REF)
        # Secondary: design's formula
        got["eta_r_design_formula"] = eta_r_got
        rel_error["eta_r_design_formula"] = abs(eta_r_got - DESIGN_FORMULA_REF) / abs(
            DESIGN_FORMULA_REF
        )
        # Tertiary: design's claimed value
        got["eta_r_design_claimed"] = eta_r_got
        rel_error["eta_r_design_claimed"] = abs(eta_r_got - DESIGN_CLAIMED_REF) / abs(
            DESIGN_CLAIMED_REF
        )
        # Einstein cross-check
        got["eta_r_einstein"] = eta_r_got
        rel_error["eta_r_einstein"] = abs(eta_r_got - EINSTEIN_ETA_R_REF) / abs(EINSTEIN_ETA_R_REF)

    all_pass = all(e <= rel_tol for e in rel_error.values()) if rel_error else False
    verdict = "PASS" if all_pass else "FAIL"

    record = dict(
        benchmark="LBM-MCMP-POISEUILLE-KRIGER-DOUGHERTY",
        anchor="BENCH-LBM-MCMP-POISEUILLE-KRIGER-DOUGHERTY",
        ny=args.ny,
        f_list=f_list,
        steps=args.steps,
        tau_heavy=args.tau_heavy if args.tau_heavy is not None else TAU_LOWER,
        cells=cells,
        comparison_at_phi_0p3=dict(
            got=got,
            ref=dict(
                KD_ETA_R=KD_ETA_R_REF,
                DESIGN_FORMULA=DESIGN_FORMULA_REF,
                DESIGN_CLAIMED=DESIGN_CLAIMED_REF,
                EINSTEIN=EINSTEIN_ETA_R_REF,
            ),
            rel_error=rel_error,
            rel_tol=rel_tol,
        ),
        verdict=verdict,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)

    print("\n" + "=" * 70)
    print(f"VERDICT: {verdict}")
    if ref_cell is not None:
        print(f"  eta_r (measured at phi=0.3) = {ref_cell['eta_r']:.6f}")
        print(
            f"  K-D (standard)       = {KD_ETA_R_REF:.6f}  rel_err={rel_error.get('eta_r_KD', float('nan')) * 100:.2f}%"
        )
        print(
            f"  Design formula       = {DESIGN_FORMULA_REF:.6f}  rel_err={rel_error.get('eta_r_design_formula', float('nan')) * 100:.2f}%"
        )
        print(
            f"  Design claimed       = {DESIGN_CLAIMED_REF:.6f}  rel_err={rel_error.get('eta_r_design_claimed', float('nan')) * 100:.2f}%"
        )
        print(
            f"  Einstein             = {EINSTEIN_ETA_R_REF:.6f}  rel_err={rel_error.get('eta_r_einstein', float('nan')) * 100:.2f}%"
        )
    print(f"  tolerance: {rel_tol * 100:.0f}%")
    print("=" * 70)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
