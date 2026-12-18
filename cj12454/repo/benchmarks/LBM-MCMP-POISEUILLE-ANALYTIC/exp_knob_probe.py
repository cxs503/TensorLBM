"""Source-isolation probe (8000 steps, anchor cell M=1 H=32 f=0.5).

edm did NOT kill the spurious current, so it is not from the SC force
discretisation.  Test the remaining common knobs:
  A. standard/viscous/guo/mirror  (baseline = current spec)
  E. standard/viscous/shift/mirror (drop Guo forcing)
  F. standard/viscous/guo/dry     (drop mirror wall fill)
  C. standard/self/guo/mirror      (drop viscous coupling)
Prints spurious_mix (abs) + ratio + drift for each.

Usage::
    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/exp_knob_probe.py
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

G_X = 5e-05
G_12 = -2.5
TAU_LOWER = 1.0
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
INTERFACE_WIDTH = 3.0
NX = 4
M, H, f, steps = 1.0, 32, 0.5, 6000


def run_one(tag, sc_form, u_eq, force_scheme, wall_mode):
    ny = H + 2
    half = f * H + 0.5
    rec = run_case(
        ny=ny,
        nx=NX,
        half=half,
        tau_lower=TAU_LOWER,
        tau_upper=TAU_LOWER,
        G_x=G_X,
        steps=steps,
        G_12=G_12,
        u_eq=u_eq,
        force_scheme=force_scheme,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode=wall_mode,
        sc_form=sc_form,
    )
    if rec.get("interrupted"):
        print(f"{tag:34s} INTERRUPTED", flush=True)
        return
    H_eff = float(ny - 2)
    y_offset = 0.5
    fin_frac = (rec["interface_crossing"] - y_offset) / H_eff
    drift = abs(fin_frac - f)
    ratio = rec["spurious_mix"] / rec["u_max_mix"] if rec["u_max_mix"] > 1e-30 else float("inf")
    print(
        f"{tag:34s} spurious={rec['spurious_mix']:.5f} ratio={ratio:.5f} "
        f"drift={drift:.5f} steady={rec['steady']} strat={rec['stratified']}",
        flush=True,
    )


def main():
    torch.set_num_threads(4)
    run_one("A standard/viscous/guo/mirror", "standard", "viscous", "guo", "mirror")
    run_one("E standard/viscous/shift/mirror", "standard", "viscous", "shift", "mirror")
    run_one("F standard/viscous/guo/dry", "standard", "viscous", "guo", "dry")
    run_one("C standard/self/guo/mirror", "standard", "self", "guo", "mirror")


if __name__ == "__main__":
    main()
