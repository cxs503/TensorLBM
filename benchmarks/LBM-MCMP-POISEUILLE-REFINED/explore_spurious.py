#!/usr/bin/env python3
"""Quick exploration of the SC-MCMP spurious-current parameter space (R3, m31536).

Runs short-horizon (5000-step) cells of the LBM-MCMP-POISEUILLE-REFINED case
across the solver knobs (G_12, force_scheme, u_eq, sc_form, interface_width,
wall_mode) and prints the spurious-current ratio + phase-separation contrast for
each, so the root cause of the 41x-over-band failure can be attributed with
evidence instead of assertion.

This is a *diagnostic* script, not the scored benchmark (run.py is).
"""

from __future__ import annotations

import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

NY, NX = 33, 4
H = float(NY - 2)
HALF = 0.5 * H + 0.5  # 16.0
GX = 5e-5
TAU_LO, TAU_UP = 1.0, 0.75
RHO_H, RHO_L = 0.7, 0.3
STEPS = 5000


def cell(tag, **kw):
    t0 = time.time()
    rec = run_case(
        ny=NY,
        nx=NX,
        half=HALF,
        tau_lower=TAU_LO,
        tau_upper=TAU_UP,
        G_x=GX,
        steps=STEPS,
        rho_heavy=RHO_H,
        rho_light=RHO_L,
        interface_width=kw.pop("interface_width", 3.0),
        mode="two_phase",
        **kw,
    )
    dt = time.time() - t0
    umax = rec["u_max_mix"]
    sp = rec["spurious_mix"]
    ratio = sp / umax if umax > 1e-30 else float("inf")
    print(
        f"[{tag:28s}] steps={rec['steps_total']:5d}  "
        f"spurious={sp:.3e}  u_max={umax:.3e}  ratio={ratio:.4f}  "
        f"phi_contrast={rec['phi_contrast']:.3f}  stratified={rec['stratified']}  "
        f"iface={rec.get('interface_crossing', float('nan')):.3f}  "
        f"finite={rec['finite']}  steady={rec['steady']}  ({dt:.1f}s)"
    )
    return dict(
        tag=tag,
        ratio=ratio,
        spurious=sp,
        umax=umax,
        phi_contrast=rec["phi_contrast"],
        stratified=rec["stratified"],
        iface=rec.get("interface_crossing"),
        finite=rec["finite"],
        steady=rec["steady"],
        steps=rec["steps_total"],
    )


def main():
    out = []
    # --- baseline (case default) ---
    out.append(
        cell(
            "baseline_g12_-2.5",
            G_12=-2.5,
            u_eq="viscous",
            force_scheme="guo",
            wall_mode="mirror",
            sc_form="standard",
        )
    )
    # --- G_12 sweep (phase-separation floor) ---
    for g12 in (-1.0, -1.5, -2.0, -2.2):
        out.append(
            cell(
                f"g12_{g12}",
                G_12=g12,
                u_eq="viscous",
                force_scheme="guo",
                wall_mode="mirror",
                sc_form="standard",
            )
        )
    # --- force scheme ---
    out.append(
        cell(
            "shift_g12_-2.5",
            G_12=-2.5,
            u_eq="viscous",
            force_scheme="shift",
            wall_mode="mirror",
            sc_form="standard",
        )
    )
    # --- u_eq forms ---
    for ueq in ("self", "mixture"):
        out.append(
            cell(
                f"ueq_{ueq}_g12_-2.5",
                G_12=-2.5,
                u_eq=ueq,
                force_scheme="guo",
                wall_mode="mirror",
                sc_form="standard",
            )
        )
    # --- sc_form ---
    for sf in ("edm", "pressure_tensor"):
        out.append(
            cell(
                f"scform_{sf}_g12_-2.5",
                G_12=-2.5,
                u_eq="viscous",
                force_scheme="guo",
                wall_mode="mirror",
                sc_form=sf,
            )
        )
    # --- wall mode ---
    out.append(
        cell(
            "dry_g12_-2.5",
            G_12=-2.5,
            u_eq="viscous",
            force_scheme="guo",
            wall_mode="dry",
            sc_form="standard",
        )
    )
    # --- interface width ---
    for w in (5.0, 8.0):
        out.append(
            cell(
                f"width_{w}_g12_-2.5",
                G_12=-2.5,
                u_eq="viscous",
                force_scheme="guo",
                wall_mode="mirror",
                sc_form="standard",
                interface_width=w,
            )
        )
    # --- G_12=-2.0 with wider interface (best-case combo) ---
    for w in (5.0, 8.0):
        out.append(
            cell(
                f"g12_-2.0_width_{w}",
                G_12=-2.0,
                u_eq="viscous",
                force_scheme="guo",
                wall_mode="mirror",
                sc_form="standard",
                interface_width=w,
            )
        )

    with open(os.path.join(_HERE, "evidence", "explore_spurious.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\n-> evidence/explore_spurious.json")


if __name__ == "__main__":
    main()
