#!/usr/bin/env python3
"""Figures for LBM-MCMP-POISEUILLE-REFINED (mission 31512, R1).

Reads the JSON produced by ``run.py`` (primary / sensitivity / free-energy arms)
and the diagnostic probe ``probe_uy_field.py`` and writes four PNGs:

  fig1_fields.png        field maps: heavy fraction alpha(x, y) and the transverse
                         velocity u_y(x, y), plus the x-averaged u_y profile
  fig2_profile.png       simulated u_x(y) vs the closed-form two-layer solution
  fig3_convergence.png   interface position and spurious ratio vs run horizon
  fig4_sensitivity.png   spurious ratio vs |G_12| and the free-energy model swap

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/make_figures.py \
        --results benchmarks/LBM-MCMP-POISEUILLE-REFINED/evidence \
        --outdir benchmarks/LBM-MCMP-POISEUILLE-REFINED/figures
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ref_audit import path_b_linear_algebra  # noqa: E402

GATE = 0.005
CS2 = 1.0 / 3.0
DPI = 110


def load(results_dir: str) -> tuple[dict, dict]:
    arms: dict = {}
    probe: dict = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as fh:
            data = json.load(fh)
        if "alpha_field" in data:
            probe = data
        for arm in data.get("arms", []):
            tag = arm.get("tag", "arm")
            # first file (sorted) wins: the canonical arm_*.json results take
            # precedence over the local cross-check copies
            arms.setdefault(tag, arm)
    return arms, probe


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(_HERE, "evidence"))
    ap.add_argument("--outdir", default=os.path.join(_HERE, "figures"))
    args = ap.parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)

    arms, probe = load(args.results)
    if "fe" not in arms and "primary" not in arms:
        print("no primary arm (fe or primary) found in", args.results)
        return 1
    prim = arms.get("fe") or arms.get("primary")
    p = prim["params"]
    ny, nx = p["ny"], p["nx"]
    H = float(ny - 2)
    y_offset = 0.5
    nu_lo = CS2 * (p["tau_lower"] - 0.5)
    nu_up = CS2 * (p["tau_upper"] - 0.5)
    G = p["G_x"]
    h = p["half"] - y_offset
    ys = np.arange(ny, dtype=float) - y_offset  # physical height above the bottom plane
    up = np.array(prim["u_profile_mix"], dtype=float)
    alpha = np.array(prim["alpha_profile"], dtype=float)

    # ---------------- fig 1: field maps -------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    if probe:
        afield = np.array(probe["alpha_field"], dtype=float)
        uyfield = np.array(probe["uy_field"], dtype=float)
        xs = np.arange(nx, dtype=float)
        Y, X = np.meshgrid(ys, xs, indexing="ij")
        im0 = ax[0].pcolormesh(X, Y, afield, cmap="viridis", shading="auto", vmin=0.0, vmax=1.0)
        ax[0].set_title("heavy fraction $\\alpha(x,y)$ (SC-MCMP, 30000 steps)")
        fig.colorbar(im0, ax=ax[0], fraction=0.046)
        vmax = float(np.abs(uyfield).max())
        im1 = ax[1].pcolormesh(X, Y, uyfield, cmap="RdBu_r", shading="auto", vmin=-vmax, vmax=vmax)
        ax[1].set_title("transverse velocity $u_y(x,y)$\n(the parasitic current)")
        fig.colorbar(im1, ax=ax[1], fraction=0.046)
        ax[2].plot(ys, probe["uy_profile"], "-", color="#6a1b9a", label=r"$u_y(y)$")
        ax[2].axvline(h, color="crimson", lw=1.0, ls="--", label="interface")
        ax[2].axhline(0.0, color="k", lw=0.6)
        ax[2].set_xlabel("y (lattice, from the bottom no-slip plane)")
        ax[2].set_ylabel(r"$u_y$")
        ax[2].set_title("x-averaged transverse velocity")
        ax[2].legend(fontsize=7)
        ax[2].grid(alpha=0.3)
    else:
        ax[0].plot(ys, alpha, "-o", ms=3, color="#1f4e79")
        ax[0].axhline(0.5, color="k", lw=0.8, ls=":")
        ax[0].axvline(h, color="crimson", lw=1.2, ls="--")
        ax[0].set_xlabel("y (lattice, from the bottom no-slip plane)")
        ax[0].set_ylabel(r"$\alpha$")
        ax[0].set_title("heavy fraction (probe run unavailable)")
        ax[0].grid(alpha=0.3)
        ax[1].plot(ys, up, "-", color="#2e7d32")
        ax[1].set_xlabel("y (lattice)")
        ax[1].set_ylabel(r"$u_x$")
        ax[1].grid(alpha=0.3)
        ax[2].axis("off")
    for a in ax[:2]:
        a.set_xlabel("x (lattice)")
        a.set_ylabel("y (lattice, from the bottom no-slip plane)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig1_fields.png"), dpi=DPI)
    plt.close(fig)

    # ---------------- fig 2: profile vs analytic ----------------------------
    indep = path_b_linear_algebra(H, h, G, nu_lo, nu_up)
    ya = np.linspace(0.0, H, 400)
    a_lo = -G / (2.0 * nu_lo)
    a_up = -G / (2.0 * nu_up)
    coef = indep["coefficients"]

    def u_analytic(yv):
        yv = np.asarray(yv, dtype=float)
        lo = a_lo * yv**2 + coef["b_lower"] * yv
        upp = a_up * yv**2 + coef["b_upper"] * yv + coef["c_upper"]
        return np.where(yv <= h, lo, upp)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(
        ya, u_analytic(ya), "-", color="#c62828", lw=1.8, label="closed-form two-layer Poiseuille"
    )
    ax.plot(
        ys[1:-1],
        up[1:-1],
        "o",
        ms=3.0,
        mfc="#1f4e79",
        mec="none",
        label="SC-MCMP simulation (30000 steps)",
    )
    ax.axvline(h, color="crimson", lw=1.0, ls="--", label=f"interface $h={h:g}$")
    ax.set_xlabel("y (lattice, from the bottom no-slip plane)")
    ax.set_ylabel(r"$u_x$")
    ax.set_title(
        "Streamwise velocity vs analytic solution\n"
        f"$\\max|u_x|$: {prim['u_max_mix']:.5f} vs {indep['u_max']:.5f} "
        f"({(prim['u_max_mix'] - indep['u_max']) / indep['u_max'] * 100:+.2f} %)"
    )
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig2_profile.png"), dpi=DPI)
    plt.close(fig)

    # ---------------- fig 3: convergence in time ----------------------------
    tags = [t for t in ("time_5000", "time_10000", "time_20000", "fe") if t in arms]
    steps = [arms[t]["params"]["steps"] for t in tags]
    frac = [arms[t]["f_final"] for t in tags]
    ratio = [arms[t]["spurious_ratio"] for t in tags]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(steps, frac, "o-", color="#1f4e79", label="measured interface fraction")
    ax[0].axhline(0.5, color="k", lw=0.8, ls=":", label="reference $f=0.5$")
    ax[0].fill_between(
        steps, 0.5 * 0.95, 0.5 * 1.05, color="#c62828", alpha=0.12, label=r"gate $\pm 5\,\%$"
    )
    ax[0].set_xlabel("steps")
    ax[0].set_ylabel("interface fraction of $H$")
    ax[0].set_title("G1 interface position vs run horizon")
    ax[0].legend(fontsize=7.5)
    ax[0].grid(alpha=0.3)

    ax[1].plot(steps, ratio, "o-", color="#6a1b9a", label=r"max$|u_y|$/max$|u_x|$ (SC-MCMP)")
    if "fe" in arms:
        ax[1].axhline(
            arms["fe"]["spurious_ratio"],
            color="#2e7d32",
            ls="--",
            label="free-energy binary model (model swap)",
        )
    ax[1].axhline(GATE, color="crimson", lw=1.4, label="gate: 0.005")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("steps")
    ax[1].set_ylabel("spurious-current ratio")
    ax[1].set_title("G3 spurious current vs run horizon")
    ax[1].legend(fontsize=7.5)
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig3_convergence.png"), dpi=DPI)
    plt.close(fig)

    # ---------------- fig 4: sensitivity ------------------------------------
    gtags = sorted(
        (t for t in arms if t.startswith("g12_")), key=lambda t: abs(float(t.split("_")[1]))
    )
    gvals = [abs(float(t.split("_")[1])) for t in gtags]
    gratio = [arms[t]["spurious_ratio"] for t in gtags]
    if not gtags:
        gtags, gvals = ["fe"], [abs(p["params"].get("G_12", 0.0))]
        gratio = [prim["spurious_ratio"]]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(gvals, gratio, "s-", color="#6a1b9a", label="SC-MCMP (this benchmark)")
    ax[0].axhline(GATE, color="crimson", lw=1.4, label="gate: 0.005")
    if "fe" in arms:
        ax[0].axhline(
            arms["fe"]["spurious_ratio"], color="#2e7d32", ls="--", label="free-energy binary model"
        )
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"$|G_{12}|$")
    ax[0].set_ylabel("spurious-current ratio")
    ax[0].set_title("G3 sensitivity to the SC coupling")
    ax[0].legend(fontsize=7.5)
    ax[0].grid(alpha=0.3, which="both")

    names, vals = [], []
    for t in ("fe", "sc"):
        if t in arms:
            names.append("free-energy" if t == "fe" else "SC-MCMP")
            vals.append(arms[t]["spurious_ratio"])
    ax[1].bar(names, vals, color=["#6a1b9a", "#2e7d32"])
    ax[1].axhline(GATE, color="crimson", lw=1.4, label="gate: 0.005")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("spurious-current ratio")
    ax[1].set_title("model swap at the benchmark parameters")
    ax[1].legend(fontsize=7.5)
    ax[1].grid(alpha=0.3, which="both", axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig4_sensitivity.png"), dpi=DPI)
    plt.close(fig)

    print("figures ->", args.outdir)
    for f in sorted(glob.glob(os.path.join(args.outdir, "*.png"))):
        print(" ", os.path.basename(f), os.path.getsize(f), "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
