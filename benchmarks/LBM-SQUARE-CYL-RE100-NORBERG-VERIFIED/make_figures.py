#!/usr/bin/env python3
"""Figures for BENCH-LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED (zero hand-copy).

Every number plotted is read from the run artifacts (results.json / series.npz /
field.npz) and the case spec (references).  Usage::

    python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/make_figures.py \
        --run runs/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED \
        --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/case.json \
        --out-dir docs/m35460/figures [--sens-results runs/.../results.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_verdict import RUN, window_sensitivity  # noqa: E402  (sibling module)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sens-results", default=None)
    ap.add_argument("--prev-results", default=None, help="R1 results.json (prior evidence)")
    ap.add_argument("--gpu-results", default=None, help="cross-device rerun results.json")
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
    axes[0].axhline(ref_cd, color="r", ls="--", label=f"ref Cd = {ref_cd}")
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
    ax.axvline(ref_st, color="r", ls="--", label=f"ref St = {ref_st}")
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

    # --- Fig 5: sensitivity (analysis window + resolution) ---
    win = window_sensitivity(run_dir / "series.npz", res)
    labels = list(win.keys())
    cd_w = [win[k]["Cd"] for k in labels]
    st_w = [win[k]["St_fft"] for k in labels]
    sens = json.loads(Path(args.sens_results).read_text()) if args.sens_results else None
    if sens is not None:
        labels = labels + [f"D={sens['D']} (last 50%)"]
        cd_w = cd_w + [sens["cd"]]
        st_w = st_w + [sens["st"]]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(x, cd_w, color="steelblue")
    axes[0].axhline(ref_cd, color="r", ls="--", label=f"ref {ref_cd}")
    axes[0].axhline(ref_cd * 0.92, color="gray", ls=":", lw=0.8)
    axes[0].axhline(ref_cd * 1.08, color="gray", ls=":", lw=0.8, label=r"$\pm 8\%$")
    axes[0].set_xticks(x, labels, rotation=20, ha="right", fontsize=7)
    axes[0].set_ylabel("Cd")
    axes[0].set_title("Cd sensitivity")
    axes[0].legend(fontsize=7)
    axes[1].bar(x, st_w, color="seagreen")
    axes[1].axhline(ref_st, color="r", ls="--", label=f"ref {ref_st}")
    axes[1].axhline(ref_st * 0.92, color="gray", ls=":", lw=0.8)
    axes[1].axhline(ref_st * 1.08, color="gray", ls=":", lw=0.8, label=r"$\pm 8\%$")
    axes[1].set_xticks(x, labels, rotation=20, ha="right", fontsize=7)
    axes[1].set_ylabel("St")
    axes[1].set_title("St sensitivity")
    axes[1].legend(fontsize=7)
    fig.suptitle("Sensitivity to analysis window and to resolution (Re=100)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_sensitivity.png", dpi=80)
    plt.close(fig)

    # --- Fig 6: verdict comparison (ref vs prior round vs this round) ---
    if args.prev_results or args.gpu_results:
        entries = [("ref (spec)", ref_cd, ref_st)]
        if args.prev_results:
            prev = json.loads(Path(args.prev_results).read_text())
            entries.append(("R1 rerun (cj15997)", prev["cd"], prev["st"]))
        entries.append(("R2 rerun (this round)", res["cd"], res["st"]))
        if args.gpu_results:
            g = json.loads(Path(args.gpu_results).read_text())
            entries.append(("R2 cross-device (cuda)", g["cd"], g["st"]))
        labels = [e[0] for e in entries]
        cd_v = [e[1] for e in entries]
        st_v = [e[2] for e in entries]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, vals, ref, name in ((axes[0], cd_v, ref_cd, "Cd"), (axes[1], st_v, ref_st, "St")):
            ax.bar(x, vals, color=["0.6", "steelblue", "seagreen", "darkorange"][: len(vals)])
            ax.axhline(ref, color="r", ls="--", lw=1.0, label=f"ref {ref}")
            ax.axhline(ref * 0.92, color="gray", ls=":", lw=0.8)
            ax.axhline(ref * 1.08, color="gray", ls=":", lw=0.8, label=r"$\pm 8\%$")
            ax.set_xticks(x, labels, rotation=18, ha="right", fontsize=7)
            ax.set_ylabel(name)
            ax.set_ylim(min(vals) * 0.9, max(vals) * 1.1)
            ax.legend(fontsize=7)
        fig.suptitle("Scored quantities vs reference (Re=100 square cylinder)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / "fig6_verdict_compare.png", dpi=80)
        plt.close(fig)

    print(json.dumps({"figures": sorted(p.name for p in out_dir.glob("*.png"))}))


if __name__ == "__main__":
    main()
