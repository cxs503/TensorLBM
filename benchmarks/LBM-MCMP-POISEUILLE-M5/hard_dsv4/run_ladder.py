#!/usr/bin/env python3
"""Resolution-ladder runner for the hard_dsv4 comoving-coupling fix.

Runs the LBM-MCMP-POISEUILLE-M5 case (M=5, two-layer Poiseuille) with the
``u_eq="comoving"`` coupling at ny=25/33/49 and writes the key quantities
(Q_total, u_interface, spurious, per-component split) plus the relative
errors against the independently-derived verified reference into
``artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/dsv4/ladder_comoving.json``.

Usage::

    PYTHONPATH=src python3 \
        benchmarks/LBM-MCMP-POISEUILLE-M5/hard_dsv4/run_ladder.py
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

from comoving_coupling import patch  # noqa: E402

patch()

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_reference,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

G_X = 5e-5
TAU_LOWER = 1.0
TAU_UPPER = 3.0
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3


def u_at_interface(ref: dict) -> float:
    """Interface velocity of the reference at y = h (lower-layer branch)."""
    h = ref["h"]
    return ref["a_low"] * h * h + ref["b_low"] * h


def run_one(ny: int, steps: int) -> dict:
    rec = run_case(
        ny=ny,
        nx=4,
        half=ny // 2,
        tau_lower=TAU_LOWER,
        tau_upper=TAU_UPPER,
        G_x=G_X,
        steps=steps,
        G_12=-2.5,
        u_eq="comoving",
        force_scheme="guo",
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=3.0,
        mode="two_phase",
    )
    nu_l, nu_u = layer_viscosities(TAU_LOWER, TAU_UPPER, RHO_HEAVY, RHO_LIGHT, "mixture")
    ref = layered_reference(ny, dict(H=float(ny - 2), h=float(ny // 2) - 0.5), G_X, nu_l, nu_u)
    Q = rec["Q_mix"]
    err_Q = (Q - ref["Q_total"]) / ref["Q_total"]
    u_prof = rec["u_profile_mix"]
    y_int = rec["interface_crossing"]
    j0 = int(y_int)
    t = y_int - j0
    u_ifc = (1.0 - t) * u_prof[j0] + t * u_prof[j0 + 1] if 0 <= j0 < ny - 1 else float("nan")
    u_ref = u_at_interface(ref)
    err_u = (u_ifc - u_ref) / u_ref
    return {
        "ny": ny,
        "steps": steps,
        "Q": Q,
        "Q_ref": ref["Q_total"],
        "err_Q": err_Q,
        "u_ifc": u_ifc,
        "u_ref": u_ref,
        "err_u": err_u,
        "finite": rec["finite"],
        "steady": rec["steady"],
        "stratified": rec["stratified"],
        "spurious": rec["spurious_mix"],
        "u_max": rec["u_max_mix"],
        "Q1": rec["Q1"],
        "Q2": rec["Q2"],
        "interface": rec["interface_crossing"],
        "phi_contrast": rec["phi_contrast"],
    }


def main() -> int:
    out = {}
    for ny, steps in ((25, 20000), (33, 30000), (49, 45000)):
        out[str(ny)] = run_one(ny, steps)
        r = out[str(ny)]
        print(
            f"ny={ny}: Q={r['Q']:.6f} err_Q={100 * r['err_Q']:+.3f}% "
            f"u_ifc={r['u_ifc']:.6f} err_u={100 * r['err_u']:+.3f}% "
            f"steady={r['steady']} spurious={r['spurious']:.5f} "
            f"Q1={r['Q1']:.6f} Q2={r['Q2']:.6f}",
            flush=True,
        )
    dst = os.path.join(
        REPO, "artifacts", "agentbench", "LBM-MCMP-POISEUILLE-M5", "dsv4", "ladder_comoving.json"
    )
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
