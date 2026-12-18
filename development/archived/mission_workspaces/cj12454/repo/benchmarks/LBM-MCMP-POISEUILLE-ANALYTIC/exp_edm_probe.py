"""Controlled probe: does the well-balanced 'edm' force form kill the spurious
current on the anchor cell (M=1, H=32, f=0.5)?

Runs the SAME cell with sc_form in {standard, edm} and prints a comparison of
the four gate quantities.  This is the discriminating experiment for the R1
fix: if 'edm' drops spurious_ratio below 0.005 AND keeps the interface
stationary, the solver fix is a one-line sc_form switch (plus regression test).

Usage::
    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/exp_edm_probe.py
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


def run_one(M, H, f, steps, sc_form, u_eq, force_scheme):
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
        return dict(tag=f"{sc_form}", interrupted=True)
    H_eff = float(ny - 2)
    y_offset = 0.5
    init_frac = (half - y_offset) / H_eff
    fin_frac = (rec["interface_crossing"] - y_offset) / H_eff
    u_max_mix = rec["u_max_mix"]
    spurious_mix = rec["spurious_mix"]
    ratio = spurious_mix / u_max_mix if u_max_mix > 1e-30 else float("inf")
    nu_lo = CS2 * (TAU_LOWER - 0.5)
    nu_up = CS2 * (tau_upper - 0.5)
    ana = layered_poiseuille(ny, half - y_offset, G_X, nu_lo, nu_up, H=H_eff)
    Q_err = (rec["Q_mix"] - ana["Q_total"]) / ana["Q_total"]
    return dict(
        tag=f"{sc_form}/{u_eq}/{force_scheme}",
        finite=rec["finite"],
        steady=rec["steady"],
        stratified=rec["stratified"],
        phi_contrast=rec["phi_contrast"],
        init_frac=init_frac,
        fin_frac=fin_frac,
        ifc_err=abs(fin_frac - f) / f,
        drift=abs(fin_frac - init_frac),
        u_max_mix=u_max_mix,
        spurious_mix=spurious_mix,
        ratio=ratio,
        Q_err=Q_err,
    )


def main():
    torch.set_num_threads(4)
    M, H, f, steps = 1.0, 32, 0.5, 30000
    rows = []
    for sc_form in ("standard", "edm"):
        r = run_one(M, H, f, steps, sc_form, "viscous", "guo")
        rows.append(r)
        print(f"\n=== {r['tag']} ===", flush=True)
        for k in (
            "finite",
            "steady",
            "stratified",
            "phi_contrast",
            "init_frac",
            "fin_frac",
            "ifc_err",
            "drift",
            "u_max_mix",
            "spurious_mix",
            "ratio",
            "Q_err",
        ):
            v = r.get(k)
            print(f"  {k:14s} = {v}", flush=True)
    print("\n=== GATES (thresholds: ifc<=0.05, drift<=0.05*f, ratio<0.005, |Q_err|<=0.10) ===")
    for r in rows:
        if r.get("interrupted"):
            print(f"  {r['tag']}: INTERRUPTED")
            continue
        ok = (
            r["ifc_err"] <= 0.05
            and r["drift"] <= 0.05 * f
            and r["ratio"] < 0.005
            and abs(r["Q_err"]) <= 0.10
        )
        print(
            f"  {r['tag']}: ifc={r['ifc_err']:.4f} drift={r['drift']:.5f} "
            f"ratio={r['ratio']:.5f} Q={r['Q_err']:+.4f} -> {'PASS' if ok else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
