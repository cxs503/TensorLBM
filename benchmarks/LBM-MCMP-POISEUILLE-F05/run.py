"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-F05.

Reuses the existing TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (same
collision / streaming / bounce-back / Guo-force path) -- this benchmark does
not re-implement the solver, it only pins the case parameters and the
reference comparison.

Case: symmetric (M=1, f=0.5) two-layer stratified Poiseuille, ny=33, nx=4,
G_x=5e-5, G_12=-2.5, mirror wall, Guo force, viscous u_eq, 30000 steps.

References (step 0, see ref_computation.py): closed-form two-layer
Poiseuille (Huang, Krafcyk & Luo 2011, Eq. 15-18) with the *verified*
half-way wall convention H = ny-2 = 31 (the design refs assumed H=ny-1=32;
the in-repo wall_calibration control fixes H=ny-2).

Gates (predeclared, from case.json tolerance):
  * interface_position  rel_tol = 0.05   (primary)
  * Q_total             rel_tol = 0.10   (secondary)
  * spurious_current    < 0.005 * U_max  (secondary)
  * u_max, u_interface  rel_tol = 0.05

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-F05/run.py \
        --out runs/mcmp_poiseuille_f05.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import importlib.util as _ilu

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    compute_tau_upper,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

torch.set_grad_enabled(False)

# ref_computation.py lives in a hyphenated dir (not an importable package);
# load it by file path.
_spec = _ilu.spec_from_file_location(
    "f05_ref", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_computation.py")
)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
case1_mcmp = _mod.case1_mcmp

# Fixed case parameters (from case.json)
G_X = 5e-05
G_12 = -2.5
U_EQ = "viscous"
FORCE_SCHEME = "guo"
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
TAU_LOWER = 1.0
INTERFACE_WIDTH = 3.0
NX = 4
NY = 33
M = 1.0
F = 0.5
STEPS_DEFAULT = 30000

# Predeclared gates
TOL_IFC = 0.05
TOL_Q = 0.10
TOL_UMAX = 0.05
TOL_UIFC = 0.05
SPURIOUS_THRESH = 0.005


def _interp(profile: list[float], y: float) -> float:
    """Linear interpolation of a row-indexed profile at float position y."""
    j = int(y)
    if j < 0 or j >= len(profile) - 1:
        return profile[min(max(j, 0), len(profile) - 1)]
    t = y - j
    return profile[j] * (1.0 - t) + profile[j + 1] * t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mcmp", choices=["mcmp"])
    ap.add_argument("--M", type=float, default=M)
    ap.add_argument("--H", type=int, default=None, help="effective height (default ny-2)")
    ap.add_argument("--f", type=float, default=F)
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--out", default="runs/mcmp_poiseuille_f05.json")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0=auto)")
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    ny = NY
    H_eff = float(ny - 2)  # verified half-way wall convention
    half = args.f * H_eff + 0.5  # float tanh centre -> interface at fraction f
    tau_upper = compute_tau_upper(TAU_LOWER, args.M)  # nu_upper = M*nu_lower (cs^2 cancels)

    print(
        f"[F05] ny={ny} nx={NX} M={args.M:g} f={args.f:g} H_eff={H_eff:g} half={half:g} "
        f"tau_lower={TAU_LOWER} tau_upper={tau_upper:.6f} steps={args.steps}",
        flush=True,
    )

    rec = run_case(
        ny=ny,
        nx=NX,
        half=half,
        tau_lower=TAU_LOWER,
        tau_upper=tau_upper,
        G_x=G_X,
        steps=args.steps,
        G_12=G_12,
        u_eq=U_EQ,
        force_scheme=FORCE_SCHEME,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode="mirror",
        sc_form="standard",
    )
    if rec.get("interrupted"):
        print(f"[F05] INTERRUPTED at step {rec['step']}", flush=True)
        return 3

    # --- References (step 0) ---
    ref = case1_mcmp(G_x=G_X, ny=ny, H=H_eff, M=args.M, f=args.f, tau_lower=TAU_LOWER)
    R = ref["refs"]

    # --- Measured quantities ---
    u_max_mix = rec["u_max_mix"]
    spurious_mix = rec["spurious_mix"]
    spurious_ratio = spurious_mix / u_max_mix if u_max_mix > 1e-30 else float("inf")
    Q_mix = rec["Q_mix"]

    # Interface position (half-way convention): fraction of H_eff.
    y_offset = 0.5
    final_fraction = (rec["interface_crossing"] - y_offset) / H_eff
    ifc_err = abs(final_fraction - args.f) / args.f

    # u_interface: mixture velocity at the interface row (tanh centre = half).
    u_profile_mix = rec["u_profile_mix"]
    u_interface = _interp(u_profile_mix, half)

    # --- Errors ---
    err = {
        "u_max": abs(u_max_mix - R["u_max"]) / abs(R["u_max"]),
        "Q_total": abs(Q_mix - R["Q_total"]) / abs(R["Q_total"]),
        "u_interface": abs(u_interface - R["u_interface"]) / abs(R["u_interface"]),
        "interface_position": ifc_err,
        "spurious_current": spurious_ratio,  # compared against absolute threshold
    }

    # --- Gates ---
    gates = {
        "finite": bool(rec["finite"]),
        "steady": bool(rec["steady"]),
        "stratified": bool(rec["stratified"]),
        "interface_position": ifc_err <= TOL_IFC,
        "Q_total": abs(Q_mix - R["Q_total"]) / abs(R["Q_total"]) <= TOL_Q,
        "spurious_current": spurious_ratio < SPURIOUS_THRESH,
        "u_max": err["u_max"] <= TOL_UMAX,
        "u_interface": err["u_interface"] <= TOL_UIFC,
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    record = dict(
        benchmark="LBM-MCMP-POISEUILLE-F05",
        anchor="BENCH-LBM-MCMP-POISEUILLE-F05",
        model=args.model,
        params=dict(
            ny=ny,
            nx=NX,
            M=args.M,
            f=args.f,
            H_eff=H_eff,
            half=half,
            tau_lower=TAU_LOWER,
            tau_upper=tau_upper,
            G_x=G_X,
            G_12=G_12,
            u_eq=U_EQ,
            force_scheme=FORCE_SCHEME,
            rho_heavy=RHO_HEAVY,
            rho_light=RHO_LIGHT,
            interface_width=INTERFACE_WIDTH,
            steps=args.steps,
            wall_mode="mirror",
            sc_form="standard",
        ),
        ref=R,
        got=dict(
            u_max=u_max_mix,
            Q_total=Q_mix,
            u_interface=u_interface,
            interface_position=final_fraction,
            spurious_current=spurious_ratio,
        ),
        rel_error=err,
        gates=gates,
        verdict=verdict,
        runtime=rec["runtime"],
        steps_total=rec["steps_total"],
        phi_contrast=rec["phi_contrast"],
        interface_crossing=rec["interface_crossing"],
        u_profile_mix=u_profile_mix,
        alpha_profile=rec["alpha_profile"],
        history=rec.get("history", []),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)

    print("\n" + "=" * 70)
    print(f"VERDICT: {verdict}")
    print(
        f"  finite={rec['finite']}  steady={rec['steady']}  stratified={rec['stratified']}  "
        f"phi_contrast={rec['phi_contrast']:.3f}"
    )
    print(
        f"  u_max:      got={u_max_mix:.6f}  ref={R['u_max']:.6f}  err={err['u_max'] * 100:.3f}%  (tol {TOL_UMAX * 100:.0f}%)"
    )
    print(
        f"  Q_total:    got={Q_mix:.6f}  ref={R['Q_total']:.6f}  err={err['Q_total'] * 100:.3f}%  (tol {TOL_Q * 100:.0f}%)"
    )
    print(
        f"  u_interface:got={u_interface:.6f}  ref={R['u_interface']:.6f}  err={err['u_interface'] * 100:.3f}%  (tol {TOL_UIFC * 100:.0f}%)"
    )
    print(
        f"  interface:  got={final_fraction:.5f}  ref={args.f}  err={ifc_err * 100:.3f}%  (tol {TOL_IFC * 100:.0f}%)"
    )
    print(f"  spurious:   got={spurious_ratio:.6f}  (threshold {SPURIOUS_THRESH})")
    print(f"  wrote {args.out}")
    print("=" * 70)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
