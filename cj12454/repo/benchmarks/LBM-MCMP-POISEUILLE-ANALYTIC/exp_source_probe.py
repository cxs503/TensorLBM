"""Source-isolation diagnostic for the spurious current on the anchor cell
(M=1, H=32, f=0.5).  Tests competing hypotheses about what generates the
~1e-2 spurious u_y:

  A. baseline            : standard / viscous / guo   (current spec)
  B. pressure_tensor     : pressure_tensor / viscous / guo  (zero-curl form)
  C. self-coupling       : standard / self / guo      (drop viscous coupling)
  D. mixture-coupling    : standard / mixture / guo
  E. shift-force         : standard / viscous / shift (drop Guo term)

Reports the ABSOLUTE spurious current (spurious_mix) and the ratio, plus
finite/steady/stratified, so we can see which knob kills the spurious current
without breaking stability or stratification.

Usage::
    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/exp_source_probe.py
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    compute_tau_upper,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

G_X = 5e-05
G_12 = -2.5
TAU_LOWER = 1.0
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
INTERFACE_WIDTH = 3.0
NX = 4
M, H, f, steps = 1.0, 32, 0.5, 15000


def run_one(tag, sc_form, u_eq, force_scheme):
    ny = H + 2
    half = f * H + 0.5
    tau_upper = compute_tau_upper(TAU_LOWER, M)
    rec = run_case(
        ny=ny,
        nx=NX,
        half=half,
        tau_lower=TAU_LOWER,
        tau_upper=tau_upper,
        G_x=G_X,
        steps=steps,
        G_12=G_12,
        u_eq=u_eq,
        force_scheme=force_scheme,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode="mirror",
        sc_form=sc_form,
    )
    if rec.get("interrupted"):
        print(f"{tag:20s} INTERRUPTED", flush=True)
        return
    H_eff = float(ny - 2)
    y_offset = 0.5
    fin_frac = (rec["interface_crossing"] - y_offset) / H_eff
    u_max_mix = rec["u_max_mix"]
    spurious_mix = rec["spurious_mix"]
    ratio = spurious_mix / u_max_mix if u_max_mix > 1e-30 else float("inf")
    nu_lo = CS2 * (TAU_LOWER - 0.5)
    nu_up = CS2 * (tau_upper - 0.5)
    ana = layered_poiseuille(ny, half - y_offset, G_X, nu_lo, nu_up, H=H_eff)
    Q_err = (rec["Q_mix"] - ana["Q_total"]) / ana["Q_total"]
    print(
        f"{tag:20s} fin={rec['finite']} st={rec['steady']} strat={rec['stratified']} "
        f"spur={spurious_mix:.6f} ratio={ratio:.5f} ifc={abs(fin_frac - f) / f:.4f} "
        f"Q={Q_err:+.4f}",
        flush=True,
    )


def main():
    torch.set_num_threads(4)
    run_one("A_baseline", "standard", "viscous", "guo")
    run_one("B_pressure_tensor", "pressure_tensor", "viscous", "guo")
    run_one("C_self", "standard", "self", "guo")
    run_one("D_mixture", "standard", "mixture", "guo")
    run_one("E_shift", "standard", "viscous", "shift")


if __name__ == "__main__":
    main()
