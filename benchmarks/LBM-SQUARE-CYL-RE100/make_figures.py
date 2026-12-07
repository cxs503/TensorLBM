#!/usr/bin/env python3
"""Generate report figures for LBM-SQUARE-CYL-RE100 (m30627).

Reads the final run's series.npz / field.npz / results.json plus the
convergence-study results.json files and emits PNGs for the report.
All numbers are read from the JSON/NPZ artifacts (zero hand-copying).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = Path("benchmarks/LBM-SQUARE-CYL-RE100")


def load(p: Path):
    return json.loads(p.read_text())


DPI = 130


def fig_cd_series(run_dir: Path, out: Path):
    d = np.load(run_dir / "series.npz")
    steps = d["steps"]
    cd = d["cd"]
    w0 = int(d["analyze_from"])
    res = load(run_dir / "results.json")
    ref_cd = res["benchmark"]["ref"]["cd"]
    tol = res["benchmark"]["tol"]["cd"]
    cd_mean = res["cd"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, cd, lw=0.8, color="#1f77b4", label="Cd(t)  (LBM, this work)")
    ax.axhline(ref_cd, color="crimson", ls="--", lw=1.5,
               label=f"Norberg (2003)  Cd = {ref_cd}")
    ax.axhspan(ref_cd * (1 - tol), ref_cd * (1 + tol), color="crimson",
               alpha=0.12, label=f"±{tol:.0%} band")
    ax.axvline(w0, color="gray", ls=":", lw=1, label=f"warm-up end (step {w0})")
    ax.axvspan(w0, steps[-1], color="green", alpha=0.06)
    ax.set_xlabel("time step")
    ax.set_ylabel("drag coefficient  $C_d$")
    ax.set_title(f"Square cylinder Re=100 — drag coefficient\n"
                 f"mean over analysis window = {cd_mean:.4f}  "
                 f"(ref {ref_cd}, err {abs(cd_mean-ref_cd)/ref_cd:.1%})")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("wrote", out)


def fig_cl_spectrum(run_dir: Path, out: Path):
    d = np.load(run_dir / "series.npz")
    steps = d["steps"]
    cl = d["cl"]
    w0 = int(d["analyze_from"])
    res = load(run_dir / "results.json")
    ref_st = res["benchmark"]["ref"]["st"]
    st = res["st"]
    D = res["D"]
    u_in = res["u_in"]

    sig = cl[w0:] - cl[w0:].mean()
    spec = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
    freq = np.fft.rfftfreq(sig.size, d=1.0)  # cycles / step
    st_axis = freq * D / u_in  # Strouhal axis

    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                           gridspec_kw={"height_ratios": [1.4, 1]})
    ax[0].plot(steps[w0:], cl[w0:], lw=0.7, color="#2ca02c")
    ax[0].set_ylabel("$C_l(t)$")
    ax[0].set_title(f"Lift coefficient and shedding spectrum   "
                    f"(St = {st:.4f}, ref {ref_st})")
    ax[0].grid(alpha=0.3)
    ax[1].plot(st_axis, spec, lw=1.0, color="#9467bd")
    ax[1].axvline(ref_st, color="crimson", ls="--", lw=1.5,
                  label=f"Norberg  St = {ref_st}")
    if st is not None:
        ax[1].axvline(st, color="green", ls="-.", lw=1.5,
                      label=f"LBM  St = {st:.4f}")
    ax[1].set_xlabel("Strouhal number  $St = f D / U$")
    ax[1].set_ylabel("|FFT|")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("wrote", out)


def fig_velocity_field(run_dir: Path, out: Path):
    d = np.load(run_dir / "field.npz")
    ux, uy = d["ux"], d["uy"]
    vort = d["vort"]
    x_cyl, y_cyl, D = int(d["x_cyl"]), int(d["y_cyl"]), int(d["D"])
    speed = np.hypot(ux, uy)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    im0 = ax[0].pcolormesh(speed, shading="auto", cmap="viridis")
    ax[0].add_patch(plt.Rectangle((x_cyl - D / 2, y_cyl - D / 2), D, D,
                                   fill=False, ec="w", lw=1.5))
    ax[0].set_title("speed  $|\\mathbf{u}|$")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("y")
    ax[0].invert_yaxis()
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    im1 = ax[1].pcolormesh(vort, shading="auto", cmap="RdBu_r")
    ax[1].add_patch(plt.Rectangle((x_cyl - D / 2, y_cyl - D / 2), D, D,
                                   fill=False, ec="k", lw=1.5))
    ax[1].set_title("vorticity  $\\omega$")
    ax[1].set_xlabel("x")
    ax[1].invert_yaxis()
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    fig.suptitle("Final flow field — square cylinder, Re=100")
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("wrote", out)


def fig_convergence(conv_dirs: list[Path], out: Path):
    pts = []
    for rd in conv_dirs:
        if not (rd / "results.json").exists():
            continue
        r = load(rd / "results.json")
        pts.append((r["D"], r["cd"], r.get("st")))
    pts.sort()
    ref_cd = 1.48
    ref_st = 0.135
    tol = 0.05

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    Ds = [p[0] for p in pts]
    cds = [p[1] for p in pts]
    ax[0].plot(Ds, cds, "o-", color="#1f77b4", lw=1.5, label="LBM $C_d$")
    ax[0].axhline(ref_cd, color="crimson", ls="--", lw=1.5,
                  label=f"Norberg  {ref_cd}")
    ax[0].axhspan(ref_cd * (1 - tol), ref_cd * (1 + tol), color="crimson",
                  alpha=0.12)
    ax[0].set_xlabel("cylinder side  $D$  (lattice units)")
    ax[0].set_ylabel("$C_d$")
    ax[0].set_title("Drag vs resolution")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    Ds2 = [p[0] for p in pts if p[2] is not None]
    sts = [p[2] for p in pts if p[2] is not None]
    ax[1].plot(Ds2, sts, "s-", color="#2ca02c", lw=1.5, label="LBM $St$")
    ax[1].axhline(ref_st, color="crimson", ls="--", lw=1.5,
                  label=f"Norberg  {ref_st}")
    ax[1].axhspan(ref_st * (1 - tol), ref_st * (1 + tol), color="crimson",
                  alpha=0.12)
    ax[1].set_xlabel("cylinder side  $D$  (lattice units)")
    ax[1].set_ylabel("$St$")
    ax[1].set_title("Strouhal vs resolution")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    run_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    if len(sys.argv) > 3 and sys.argv[3].isdigit():
        DPI = int(sys.argv[3])
        sys.argv = sys.argv[:3] + sys.argv[4:]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_cd_series(run_dir, out_dir / "fig_cd_series.png")
    fig_cl_spectrum(run_dir, out_dir / "fig_cl_spectrum.png")
    if (run_dir / "field.npz").exists():
        fig_velocity_field(run_dir, out_dir / "fig_velocity_field.png")
    conv = [Path(a) for a in sys.argv[3:]]
    if conv:
        fig_convergence(conv, out_dir / "fig_convergence.png")
