#!/usr/bin/env python3
"""Generate report figures for LBM-CYL-DRAG-RE100 from the run artifacts.

Reads:  runs/LBM-CYL-DRAG-RE100/{results.json, series.npz, field.npz}
Writes: docs/m31924/figs/{field_vort.png, cd_time.png, cl_time.png,
        estimators.png}

Usage:  python3 benchmarks/LBM-CYL-DRAG-RE100/make_figures.py \
            --run runs/LBM-CYL-DRAG-RE100 --out docs/m31924/figs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(run: Path):
    res = json.loads((run / "results.json").read_text())
    ser = np.load(run / "series.npz")
    field = None
    if (run / "field.npz").exists():
        field = np.load(run / "field.npz")
    return res, ser, field


def fig_field(field, out: Path):
    if field is None:
        return None
    ux, uy = field["ux"], field["uy"]
    vort = field["vort"]
    x_cyl, y_cyl, D, u_in, radius = (
        float(field["x_cyl"]),
        float(field["y_cyl"]),
        float(field["D"]),
        float(field["u_in"]),
        float(field["radius"]),
    )
    # zoom to the cylinder + near wake
    x0, x1 = int(x_cyl - 4 * D), int(x_cyl + 8 * D)
    y0, y1 = int(y_cyl - 4 * D), int(y_cyl + 4 * D)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(ux.shape[1], x1), min(ux.shape[0], y1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    im = ax.pcolormesh(
        np.arange(x0, x1),
        np.arange(y0, y1),
        vort[y0:y1, x0:x1],
        shading="auto",
        cmap="RdBu_r",
        vmin=-max(1e-12, abs(vort).max()),
        vmax=max(1e-12, abs(vort).max()),
    )
    th = np.linspace(0, 2 * np.pi, 128)
    ax.plot(x_cyl + radius * np.cos(th), y_cyl + radius * np.sin(th), "k-", lw=1.2)
    ax.set_xlabel("x / dx")
    ax.set_ylabel("y / dx")
    ax.set_title("Vorticity field (final step), Re = 100")
    fig.colorbar(im, ax=ax, label=r"$\omega$ (lattice units)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def fig_cd(ser, res, out: Path):
    cd = ser["cd"]
    steps = ser["steps"]
    w0, w1 = int(ser["analyze_from"]), int(ser["analyze_to"])
    ref = res["benchmark"]["ref"]["Cd_mean"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(steps, cd, lw=0.7, color="tab:blue", label="Cd(t) — standard MEM")
    if "cd_pair" in ser:
        ax.plot(
            steps,
            ser["cd_pair"],
            lw=0.6,
            color="tab:green",
            alpha=0.8,
            label="Cd(t) — pair estimator",
        )
    if "cd_legacy" in ser:
        ax.plot(
            steps,
            ser["cd_legacy"],
            lw=0.6,
            color="tab:orange",
            alpha=0.8,
            label="Cd(t) — wet-node (diagnostic)",
        )
    ax.axvspan(w0, w1, color="grey", alpha=0.18, label="analysis window")
    ax.axhline(ref, color="r", ls="--", lw=1.2, label=f"Roshko (1954) ref = {ref}")
    cd_mean = res["benchmark"]["got"]["Cd_mean"]
    ax.axhline(cd_mean, color="tab:blue", ls=":", lw=1.2, label=f"mean = {cd_mean}")
    ax.set_xlabel("step")
    ax.set_ylabel("$C_D$")
    ax.set_title("Drag coefficient vs time, Re = 100")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def fig_cl(ser, res, out: Path):
    cl = ser["cl"]
    steps = ser["steps"]
    w0, w1 = int(ser["analyze_from"]), int(ser["analyze_to"])
    st = res["benchmark"]["got"]["St"]
    ref_st = res["benchmark"]["ref"]["St"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(steps[w0:w1], cl[w0:w1], lw=0.8, color="tab:purple", label="Cl(t) in window")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("step")
    ax.set_ylabel("$C_L$")
    st_txt = f"St = {st}" if st is not None else "St = n/a"
    ax.set_title(f"Lift oscillation (vortex shedding), {st_txt} (ref {ref_st})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/LBM-CYL-DRAG-RE100")
    ap.add_argument("--out", default="docs/m31924/figs")
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res, ser, field = load(run)
    written = []
    for name, fn in [
        ("field_vort.png", lambda p: fig_field(field, p)),
        ("cd_time.png", lambda p: fig_cd(ser, res, p)),
        ("cl_time.png", lambda p: fig_cl(ser, res, p)),
    ]:
        p = out / name
        r = fn(p)
        if r is not None:
            written.append(str(r))
    print(json.dumps({"figures": written}))


if __name__ == "__main__":
    main()
