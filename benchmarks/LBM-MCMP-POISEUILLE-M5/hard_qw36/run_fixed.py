#!/usr/bin/env python3
"""
Test runner for LBM-MCMP-POISEUILLE-M5 with the viscous_fixed patch.

Applies the monkey-patch and runs the simulation with u_eq="viscous_fixed".
"""

import argparse
import json
import os
import sys

# Apply the patch BEFORE importing the simulation code
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

# Apply patch
import importlib.util

spec = importlib.util.spec_from_file_location(
    "patch_collide", os.path.join(HERE, "patch_collide.py")
)
patch_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch_mod)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (
    layer_viscosities,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case


def compute_refs(ny, G_x, tau_lower, tau_upper, rho_heavy, rho_light):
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


def main():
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
    ap.add_argument("--u-eq", default="viscous_fixed")
    ap.add_argument("--force-scheme", default="guo")
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "..", "..", "..", "runs", "mcmp_poiseuille_m5_fixed.json"),
    )
    args = ap.parse_args()

    ny, nx = args.ny, args.nx
    half = ny // 2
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

    import math

    u_mix_prof = rec["u_profile_mix"]
    y_int = rec["interface_crossing"]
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
        "ref_profile_verified": verified["profile"],
        "history": rec["history"],
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(
        json.dumps(
            {
                "u_eq": args.u_eq,
                "finite": out["finite"],
                "steady": out["steady"],
                "stratified": out["stratified"],
                "phi_contrast": out["phi_contrast"],
                "interface_crossing": y_int,
                "Q_mix": Q_mix,
                "u_ifc_model": u_ifc_model,
                "spurious_mix": rec["spurious_mix"],
                "ref_verified_Q": verified["Q_total"],
                "ref_verified_uifc": verified["u_interface"],
                "relerr_Q_verified": out["rel_error_vs_verified"]["Q_total"],
                "relerr_uifc_verified": out["rel_error_vs_verified"]["u_interface"],
                "out": args.out,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
