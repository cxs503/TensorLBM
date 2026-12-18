#!/usr/bin/env python3
"""One-click reproducible runner for LBM-MCMP-POISEUILLE-M5 (mission m33046, round 1).

SC-MCMP (Shan-Chen two-component) stratified Poiseuille flow with viscosity
ratio M=5 (tau_lower=1.0, tau_upper=3.0), ny=33, Guo force, viscous u_eq,
30000 steps.  Reuses the existing A-arm harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (no new
solver code) and the closed-form two-layer reference
``benchmarks/verified/mcmp_stratified_poiseuille/analytic.py``.

Reference verification (step 0 of the ticket):
  * design ref (ticket): cell-centre wall convention H=ny-1=32, per-component
    viscosities nu=(1/6, 5/6)  ->  Q_total=0.32768, u_interface=0.0128
  * verified ref (repo): the wall-calibration control in
    benchmarks/verified/mcmp_stratified_poiseuille (REPORT.md section 2)
    measures the no-slip planes at H=ny-2=31 (cell-centre is 4-8% low), and
    the co-moving two-component BGK momentum equation carries the
    density-weighted mixture viscosity (spec.json: primary rule)
    ->  Q_total=0.25301, u_interface=0.012136
Both are computed here from analytic.py (zero hand-copy) and the verdict is
stated against the verified ref, with the design ref reported alongside.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/run.py \
        --M 5 --ny 33 --steps 30000 --out runs/mcmp_poiseuille_m5.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402


def compute_refs(
    ny: int, G_x: float, tau_lower: float, tau_upper: float, rho_heavy: float, rho_light: float
) -> dict:
    """Both reference conventions, computed from the closed-form solution."""
    half = ny // 2
    nu_l_c, nu_u_c = layer_viscosities(tau_lower, tau_upper, rho_heavy, rho_light, "component")
    nu_l_m, nu_u_m = layer_viscosities(tau_lower, tau_upper, rho_heavy, rho_light, "mixture")
    # design ref: cell-centre (H=ny-1, h=half) + component rule
    cc = layered_poiseuille(ny, half, G_x, nu_l_c, nu_u_c, H=float(ny - 1))
    # verified ref: half-way (H=ny-2, h=half-0.5) + mixture rule
    hw = layered_poiseuille(ny, half - 0.5, G_x, nu_l_m, nu_u_m, H=float(ny - 2))
    return {
        "design_cellcentre_component": {
            "H": ny - 1,
            "h": half,
            "nu_lower": nu_l_c,
            "nu_upper": nu_u_c,
            "Q_total": cc["Q_total"],
            "u_interface": cc["u_interface"],
            "Q_lower": cc["Q_lower"],
            "Q_upper": cc["Q_upper"],
            "profile": cc["profile"],
        },
        "verified_halfway_mixture": {
            "H": ny - 2,
            "h": half - 0.5,
            "nu_lower": nu_l_m,
            "nu_upper": nu_u_m,
            "Q_total": hw["Q_total"],
            "u_interface": hw["u_interface"],
            "Q_lower": hw["Q_lower"],
            "Q_upper": hw["Q_upper"],
            "profile": hw["profile"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=float, default=5.0)
    ap.add_argument("--ny", type=int, default=33)
    ap.add_argument("--nx", type=int, default=4)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--G-x", dest="Gx", type=float, default=5e-5)
    ap.add_argument("--G-12", dest="G12", type=float, default=-2.5)
    ap.add_argument("--tau-lower", type=float, default=1.0)
    ap.add_argument("--rho-heavy", type=float, default=0.7)
    ap.add_argument("--rho-light", type=float, default=0.3)
    ap.add_argument("--u-eq", default="viscous")
    ap.add_argument("--force-scheme", default="guo")
    ap.add_argument("--out", default=os.path.join(REPO, "runs", "mcmp_poiseuille_m5.json"))
    args = ap.parse_args()

    ny, nx = args.ny, args.nx
    half = ny // 2
    # tau_upper from M: nu = cs^2 (tau - 1/2)  ->  tau_upper = 1/2 + M (tau_lower - 1/2)
    tau_upper = 0.5 + args.M * (args.tau_lower - 0.5)

    refs = compute_refs(ny, args.Gx, args.tau_lower, tau_upper, args.rho_heavy, args.rho_light)

    rec = run_case(
        ny=ny,
        nx=nx,
        half=half,
        tau_lower=args.tau_lower,
        tau_upper=tau_upper,
        G_x=args.Gx,
        steps=args.steps,
        G_12=args.G12,
        u_eq=args.u_eq,
        force_scheme=args.force_scheme,
        rho_heavy=args.rho_heavy,
        rho_light=args.rho_light,
        interface_width=3.0,
        mode="two_phase",
    )

    # ---- model quantities -------------------------------------------------
    u_mix_prof = rec["u_profile_mix"]
    y_int = rec["interface_crossing"]
    # interpolated mixture velocity at the interface
    j0 = int(math.floor(y_int))
    if 0 <= j0 < ny - 1:
        t = y_int - j0
        u_ifc_model = (1.0 - t) * u_mix_prof[j0] + t * u_mix_prof[j0 + 1]
    else:
        u_ifc_model = float("nan")
    Q_mix = rec["Q_mix"]

    def relerr(got, ref):
        return (got - ref) / ref

    design = refs["design_cellcentre_component"]
    verified = refs["verified_halfway_mixture"]

    out = {
        "case": "LBM-MCMP-POISEUILLE-M5",
        "mission_id": 33046,
        "round": 1,
        "config": {
            "M": args.M,
            "ny": ny,
            "nx": nx,
            "half": half,
            "tau_lower": args.tau_lower,
            "tau_upper": tau_upper,
            "G_x": args.Gx,
            "G_12": args.G12,
            "steps": args.steps,
            "u_eq": args.u_eq,
            "force_scheme": args.force_scheme,
            "rho_heavy": args.rho_heavy,
            "rho_light": args.rho_light,
        },
        "runtime": rec["runtime"],
        "finite": rec["finite"],
        "steady": rec["steady"],
        "stratified": rec["stratified"],
        "phi_contrast": rec["phi_contrast"],
        "interface_crossing": y_int,
        "got": {
            "Q_total": Q_mix,
            "u_interface": u_ifc_model,
            "u_max_mix": rec["u_max_mix"],
            "spurious_mix": rec["spurious_mix"],
            "mass_drift_1": rec["mass_drift_1"],
            "mass_drift_2": rec["mass_drift_2"],
        },
        "ref_design": {
            k: design[k] for k in ("H", "h", "nu_lower", "nu_upper", "Q_total", "u_interface")
        },
        "ref_verified": {
            k: verified[k] for k in ("H", "h", "nu_lower", "nu_upper", "Q_total", "u_interface")
        },
        "rel_error_vs_design": {
            "Q_total": relerr(Q_mix, design["Q_total"]),
            "u_interface": relerr(u_ifc_model, design["u_interface"]),
        },
        "rel_error_vs_verified": {
            "Q_total": relerr(Q_mix, verified["Q_total"]),
            "u_interface": relerr(u_ifc_model, verified["u_interface"]),
        },
        "u_profile_mix": u_mix_prof,
        "ref_profile_design": design["profile"],
        "ref_profile_verified": verified["profile"],
        "history": rec["history"],
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(
        json.dumps(
            {
                "finite": out["finite"],
                "steady": out["steady"],
                "stratified": out["stratified"],
                "phi_contrast": out["phi_contrast"],
                "interface_crossing": y_int,
                "Q_mix": Q_mix,
                "u_ifc_model": u_ifc_model,
                "ref_design_Q": design["Q_total"],
                "ref_verified_Q": verified["Q_total"],
                "relerr_Q_design": out["rel_error_vs_design"]["Q_total"],
                "relerr_Q_verified": out["rel_error_vs_verified"]["Q_total"],
                "relerr_uifc_design": out["rel_error_vs_design"]["u_interface"],
                "relerr_uifc_verified": out["rel_error_vs_verified"]["u_interface"],
                "out": args.out,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
