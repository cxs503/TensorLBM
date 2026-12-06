#!/usr/bin/env python3
"""Figures for LBM-SQUARE-CYL-RE100-NORBERG (all numbers from run artifacts, zero hand-copy).

Usage::

    python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/make_figures.py \
        --run runs/LBM-SQUARE-CYL-RE100-NORBERG \
        --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/case.json \
        --out-dir docs/m30177/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    case = json.loads(Path(args.case).read_text())
    res = json.loads((run_dir / "results.json").read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    D = res["D"]
    u_in = res["u_in"]
    w0 = res["analyze_from"]
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    ref_cd = float(refs["Cd"]["value"])
    ref_st = float(refs["St"]["value"])

    ser = np.load(run_dir / "series.npz")
    steps = ser["steps"]
    cd, cl = ser["cd"], ser["cl"]
    fld = np.load(run_dir / "field.npz")
    vort = fld["vort"]
    x_cyl, y_cyl = float(fld["x_cyl"]), float(fld["y_cyl"])

    # --- Fig 1: vorticity field (wake vortex street), cropped to wake region ---
    x_lo, x_hi = int(x_cyl - 2 * D), int(x_cyl + 26 * D)
    y_lo, y_hi = int(y_cyl - 15 * D), int(y_cyl + 15 * D)
    x_lo, x_hi = max(0, x_lo), min(vort.shape[1], x_hi)
    y_lo, y_hi = max(0, y_lo), min(vort.shape[0], y_hi)
    vort_c = vort[y_lo:y_hi, x_lo:x_hi]
    fig, ax = plt.subplots(figsize=(7, 5))
    vmax = float(np.percentile(np.abs(vort_c), 99.5))
    im = ax.imshow(
        vort_c,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=[x_lo, x_hi, y_lo, y_hi],
    )
    ax.add_patch(
        plt.Rectangle((x_cyl - D / 2, y_cyl - D / 2), D, D, fill=False, edgecolor="k", lw=1.5)
    )
    ax.set_title(f"Vorticity field, wake region (final step), square cylinder Re=100, D={D}")
    ax.set_xlabel("x (lattice)")
    ax.set_ylabel("y (lattice)")
    fig.colorbar(im, ax=ax, label=r"$\omega$ (1/lattice step)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_vorticity.png", dpi=80)
    plt.close(fig)

    # --- Fig 2: Cd/Cl time series over analysis window ---
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    t = (steps[w0:] - w0) / D * u_in  # t* = t U / D (analysis window)
    axes[0].plot(t, cd[w0:], lw=0.5, alpha=0.7)
    axes[0].axhline(ref_cd, color="r", ls="--", label=f"Norberg 1993 Cd = {ref_cd}")
    axes[0].axhline(res["cd"], color="b", ls=":", label=f"mean Cd = {res['cd']}")
    axes[0].set_ylabel("Cd")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].plot(t, cl[w0:], lw=0.5, alpha=0.7, color="g")
    axes[1].set_ylabel("Cl")
    axes[1].set_xlabel(r"$t^* = t\,U/D$")
    axes[1].set_title(f"Cd/Cl time series (analysis window, step {w0}+), Re=100")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_cd_cl_series.png", dpi=80)
    plt.close(fig)

    # --- Fig 3: lift spectrum with peak ---
    sig = cl[w0:] - cl[w0:].mean()
    spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
    freq = np.fft.rfftfreq(sig.size, d=1.0) * D / u_in  # St axis
    k = int(np.argmax(spec[1:])) + 1
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(freq[1:], spec[1:], lw=0.8)
    ax.axvline(ref_st, color="r", ls="--", label=f"Norberg 1993 St = {ref_st}")
    if res["st"] is not None:
        ax.axvline(res["st"], color="b", ls=":", label=f"FFT peak St = {res['st']}")
    ax.plot(freq[k], spec[k], "ko", ms=5)
    ax.set_xlabel(r"St = f D / U")
    ax.set_ylabel("|FFT(Cl)|")
    ax.set_title("Lift spectrum (Hann window), analysis window")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_lift_spectrum.png", dpi=80)
    plt.close(fig)

    # --- Fig 4: Cd convergence (cumulative mean over analysis window) ---
    # cumulative mean of cd itself
    cmean = np.cumsum(cd[w0:]) / np.arange(1, cd[w0:].size + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, cmean, lw=1.0, label="cumulative mean Cd")
    ax.axhline(ref_cd, color="r", ls="--", label=f"ref Cd = {ref_cd}")
    ax.axhline(ref_cd * 0.92, color="gray", ls=":", lw=0.8)
    ax.axhline(ref_cd * 1.08, color="gray", ls=":", lw=0.8, label=r"$\pm 8\%$ band")
    ax.set_xlabel(r"$t^* = t\,U/D$ (analysis window)")
    ax.set_ylabel("Cd")
    ax.set_title("Cd convergence (cumulative mean)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_cd_convergence.png", dpi=80)
    plt.close(fig)

    print(json.dumps({"figures": sorted(p.name for p in out_dir.glob("*.png"))}))


if __name__ == "__main__":
    main()
