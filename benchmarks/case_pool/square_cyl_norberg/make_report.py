#!/usr/bin/env python3
"""Figure generator for CASE-LBM-SQUARE-CYL-NORBERG.

Reads the run artifacts (series_D{D}.npz, field_D{D}.npz, result_D{D}.json)
and writes four publication figures into the same directory:

  fig1_vorticity.png   vorticity field with the square obstacle
  fig2_forces.png      drag/lift coefficient time series (analysis window shaded)
  fig3_spectrum.png    Hann-windowed FFT of the lift signal with the peak
  fig4_ref_vs_got.png  ref vs got (St, Cd) with the ledger tolerance bands

Usage::

    PYTHONPATH=src python3 benchmarks/case_pool/square_cyl_norberg/make_report.py \
        --run-dir runs/square_cyl_norberg --D 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/square_cyl_norberg")
    ap.add_argument("--D", type=int, default=20)
    args = ap.parse_args()
    rd = Path(args.run_dir)
    D = args.D

    res = json.loads((rd / f"result_D{D}.json").read_text())
    ser = np.load(rd / f"series_D{D}.npz")
    cd, cl, w0 = ser["cd"], ser["cl"], int(ser["analyze_from"])
    t = np.arange(len(cd))
    ref, got, tol = res["benchmark"]["ref"], res["benchmark"]["got"], res["benchmark"]["tol"]

    # fig 1: vorticity field
    fld = np.load(rd / f"field_D{D}.npz")
    vort, ux, uy = fld["vort"], fld["ux"], fld["uy"]
    x0, y0, side = int(fld["x0"]), int(fld["y0"]), int(fld["D"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=90)
    vmax = float(np.abs(vort).max())
    cs = ax.contourf(vort, levels=25, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.add_patch(plt.Rectangle((x0, y0), side, side, fill=False, ec="k", lw=1.5))
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title(f"Vorticity, square cylinder Re=200 (D={D} cells, blockage 1/20)")
    fig.colorbar(cs, ax=ax, label=r"$\omega$ (lattice units)")
    fig.tight_layout()
    fig.savefig(rd / "fig1_vorticity.png")
    plt.close(fig)

    # fig 2: force time series
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.2), dpi=90, sharex=True)
    a1.plot(t, cd, lw=0.6, color="tab:blue")
    a1.axhline(ref["cd"], color="r", ls="--", lw=1, label=f"Norberg 1993 Cd = {ref['cd']}")
    a1.axvline(w0, color="gray", ls=":", lw=1)
    a1.set_ylabel(r"$C_d(t)$")
    a1.legend(loc="upper right", fontsize=8)
    a2.plot(t, cl, lw=0.6, color="tab:green")
    a2.axhline(0.0, color="k", lw=0.5)
    a2.set_ylabel(r"$C_l(t)$")
    a2.set_xlabel("t (lattice steps)")
    a2.set_title(f"Drag and lift, analysis window from step {w0}")
    fig.tight_layout()
    fig.savefig(rd / "fig2_forces.png")
    plt.close(fig)

    # fig 3: FFT spectrum of lift
    sig = cl[w0:] - cl[w0:].mean()
    spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
    freq = np.fft.rfftfreq(sig.size, d=1.0) * D / res["u_in"]  # in St units
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=90)
    ax.semilogy(freq, spec, lw=0.8)
    k = int(np.argmax(spec[1:])) + 1
    ax.axvline(freq[k], color="r", ls="--", lw=1, label=f"peak St = {got['st']}")
    ax.axvline(ref["st"], color="k", ls=":", lw=1, label=f"Norberg 1993 St = {ref['st']}")
    ax.set_xlabel("St")
    ax.set_ylabel("|FFT(Cl)|")
    ax.set_title("Lift-signal spectrum (Hann window)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(rd / "fig3_spectrum.png")
    plt.close(fig)

    # fig 4: ref vs got with tolerance bands
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=90)
    for ax, key, name in ((b1, "st", "Strouhal number"), (b2, "cd", "Mean drag coefficient")):
        r, g, tl = ref[key], got[key], tol[key]
        ax.bar([0, 1], [r, g], width=0.5, color=["tab:gray", "tab:blue"])
        ax.axhspan(
            r * (1 - tl), r * (1 + tl), color="green", alpha=0.15, label=f"tolerance {tl:.0%}"
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Norberg 1993", "LBM (this work)"])
        ax.set_title(f"{name}: err = {res['benchmark']['err'][key]:.2%}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(rd / "fig4_ref_vs_got.png")
    plt.close(fig)

    print(
        json.dumps(
            {
                "figures": [
                    "fig1_vorticity.png",
                    "fig2_forces.png",
                    "fig3_spectrum.png",
                    "fig4_ref_vs_got.png",
                ],
                "run_dir": str(rd),
            }
        )
    )


if __name__ == "__main__":
    main()
