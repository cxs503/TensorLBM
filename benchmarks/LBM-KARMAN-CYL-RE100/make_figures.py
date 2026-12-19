#!/usr/bin/env python3
"""Generate report figures for LBM-KARMAN-CYL-RE100 from run artifacts.

Figures:
  1. Vorticity field (final snapshot) — Karman street visualisation.
  2. Cd/Cl time series (analysis window) — shedding fingerprint.
  3. St spectral peak (FFT of lift) — frequency estimate.
  4. St/Cd vs D convergence (D=40 vs D=60) — grid-convergence check.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-KARMAN-CYL-RE100/make_figures.py \
        --runs runs/karman_re100_D40 runs/karman_re100_D60 --out docs/m33272/figs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_run(run_dir: Path) -> dict:
    res = json.loads((run_dir / "results.json").read_text())
    series = np.load(run_dir / "series.npz")
    field = np.load(run_dir / "field.npz")
    return {"res": res, "series": series, "field": field}


def fig_vorticity(run: dict, out: Path) -> Path:
    field = run["field"]
    vort = field["vort"]
    D = int(run["res"]["D"])
    x_cyl = float(field["x_cyl"])
    y_cyl = float(field["y_cyl"])
    fig, ax = plt.subplots(figsize=(10, 4))
    vmax = float(np.abs(vort).max())
    im = ax.imshow(vort, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", origin="lower")
    # cylinder outline
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(x_cyl + D / 2 * np.cos(theta), y_cyl + D / 2 * np.sin(theta), "k", lw=1.5)
    ax.set_xlabel("x (lattice)")
    ax.set_ylabel("y (lattice)")
    ax.set_title(f"Vorticity field, D={D}, Re=100 (final snapshot)")
    plt.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    p = out / f"field_vort_D{D}.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_forces(run: dict, out: Path) -> Path:
    res = run["res"]
    series = run["series"]
    D = int(res["D"])
    w0 = int(series["analyze_from"])
    steps = series["steps"]
    cd = series["cd"]
    cl = series["cl"]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(steps[w0:], cd[w0:], label="Cd (Ladd)")
    ax[0].plot(steps[w0:], series["cd_pair"][w0:], "--", label="Cd (pair ledger)", alpha=0.7)
    ax[0].axhline(
        res["benchmark"]["ref"]["cd"],
        color="r",
        ls=":",
        label=f"ref {res['benchmark']['ref']['cd']}",
    )
    ax[0].set_ylabel("Cd")
    ax[0].legend()
    ax[0].set_title(f"D={D}, Re=100 — drag/lift time series (analysis window)")
    ax[1].plot(steps[w0:], cl[w0:], label="Cl (Ladd)")
    ax[1].plot(steps[w0:], series["cl_pair"][w0:], "--", label="Cl (pair ledger)", alpha=0.7)
    ax[1].set_ylabel("Cl")
    ax[1].set_xlabel("step")
    ax[1].legend()
    fig.tight_layout()
    p = out / f"cd_cl_time_D{D}.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_st_fft(run: dict, out: Path) -> Path:
    res = run["res"]
    series = run["series"]
    D = int(res["D"])
    u_in = float(res["u_in"])
    w0 = int(series["analyze_from"])
    cl = series["cl"][w0:]
    signal = cl - cl.mean()
    spec = np.abs(np.fft.rfft(signal * np.hanning(signal.size)))
    freqs = np.fft.rfftfreq(signal.size)
    st_axis = freqs * D / u_in
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(st_axis, spec, lw=1.2)
    ax.axvline(
        res["benchmark"]["ref"]["st"],
        color="r",
        ls=":",
        label=f"ref St={res['benchmark']['ref']['st']}",
    )
    if res.get("st") is not None:
        ax.axvline(res["st"], color="g", ls="--", label=f"got St={res['st']}")
    ax.set_xlabel("Strouhal number St = f·D/U")
    ax.set_ylabel("|FFT(Cl)| (Hann)")
    ax.set_title(f"D={D}, Re=100 — lift spectrum")
    ax.legend()
    fig.tight_layout()
    p = out / f"st_fft_D{D}.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_convergence(runs: list[dict], out: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for run in runs:
        res = run["res"]
        D = int(res["D"])
        ax[0].plot(D, res["st"], "o", label=f"D={D}")
        ax[1].plot(D, res["cd"], "o", label=f"D={D}")
    ax[0].axhline(runs[0]["res"]["benchmark"]["ref"]["st"], color="r", ls=":", label="ref St")
    ax[1].axhline(runs[0]["res"]["benchmark"]["ref"]["cd"], color="r", ls=":", label="ref Cd")
    ax[0].set_xlabel("D (lattice)")
    ax[0].set_ylabel("St")
    ax[0].legend()
    ax[1].set_xlabel("D (lattice)")
    ax[1].set_ylabel("Cd_mean")
    ax[1].legend()
    fig.suptitle("Grid-convergence: St and Cd_mean vs D (Re=100)")
    fig.tight_layout()
    p = out / "st_cd_convergence.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="docs/m33272/figs")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(Path(r)) for r in args.runs]
    figs = []
    for run in runs:
        figs.append(fig_vorticity(run, out))
        figs.append(fig_forces(run, out))
        figs.append(fig_st_fft(run, out))
    if len(runs) >= 2:
        figs.append(fig_convergence(runs, out))
    print(json.dumps([str(f) for f in figs]))


if __name__ == "__main__":
    main()
