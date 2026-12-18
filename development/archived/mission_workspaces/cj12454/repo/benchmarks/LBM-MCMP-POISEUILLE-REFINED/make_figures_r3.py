#!/usr/bin/env python3
"""R3 figures for LBM-MCMP-POISEUILLE-REFINED (mission 31536).

Generates the four report figures from the R3 evidence:

  fig1_fields.png   free-energy order-parameter field alpha(x,y) and the
                    transverse velocity u_y(x,y) (the spurious current is at
                    the round-off floor, 4.9e-08 * u_max)
  fig2_profile.png  free-energy u_x(y) vs the closed-form two-layer Poiseuille
                    solution (Q within 4.75%, u_max within 0.35%)
  fig3_convergence.png  spurious ratio vs run horizon (free-energy primary:
                    1/t^2 decay to the round-off floor; SC-MCMP diagnostic:
                    plateau at 0.20-0.29024, 40-58x over the band)
  fig4_sensitivity.png  spurious ratio vs |G_12| (SC-MCMP diagnostic:
                    super-linear growth, 0.0048 at -1.8 -> 0.2049 at -2.5;
                    free-energy primary: 4.9e-08, 5 decades below)

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/make_figures_r3.py \
        --outdir benchmarks/LBM-MCMP-POISEUILLE-REFINED/figures
"""

from __future__ import annotations

import argparse
import json
import math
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
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

import torch  # noqa: E402

from tensorlbm.phasefield.free_energy_closed_channel import (  # noqa: E402
    ClosedChannelConfig,
    FreeEnergyClosedChannel,
)

GATE = 0.005
CS2 = 1.0 / 3.0
DPI = 110
NY, NX = 33, 4
H = float(NY - 2)
F = 0.5
HALF = F * H + 0.5
GX = 5e-5
STEPS = 30000


def _run_fe() -> tuple[FreeEnergyClosedChannel, list[dict]]:
    """Run the free-energy channel (30000 steps) and return (model, series)."""
    tanh_10_90 = 2.0 * math.atanh(0.8)
    xi_target = 4.645 / tanh_10_90
    kappa = 0.5 * 0.1 * xi_target**2
    cfg = ClosedChannelConfig(
        ny=NY,
        nx=NX,
        A=0.1,
        kappa=kappa,
        Gamma=0.05,
        tau_f=0.875,
        tau_phi=2.0,
        G_x=GX,
        dtype=torch.float64,
    )
    ch = FreeEnergyClosedChannel(cfg)
    ch.init_stratified(y0=HALF)
    series = []
    for step in range(1, STEPS + 1):
        ch.step()
        if step % 1000 == 0:
            rho, ux, uy, phi = ch.macroscopic()
            u_max = float(ux[1:-1].abs().max())
            uy_max = float(uy[1:-1].abs().max())
            Q = float(ux.mean(dim=1)[1:-1].sum())
            series.append(
                dict(
                    step=step,
                    u_max=u_max,
                    uy_max=uy_max,
                    ratio=uy_max / u_max if u_max > 1e-30 else float("inf"),
                    Q=Q,
                )
            )
    return ch, series


def _analytic_profile() -> np.ndarray:
    """Closed-form two-layer Poiseuille u_x(y) on the half-way wall convention."""
    from benchmarks.verified.mcmp_stratified_poiseuille.analytic import layered_poiseuille

    nu_lo = CS2 * (1.0 - 0.5)
    nu_up = CS2 * (0.75 - 0.5)
    h = HALF - 0.5
    ana = layered_poiseuille(NY, h, GX, nu_lo, nu_up, H=H)
    return np.array(ana["profile"], dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(_HERE, "figures"))
    ap.add_argument("--evidence", default=os.path.join(_HERE, "evidence"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # --- run the free-energy model and collect the field data ---
    ch, series = _run_fe()
    rho, ux, uy, phi = ch.macroscopic()
    alpha = 0.5 * (phi + 1.0)
    alpha_row = alpha.mean(dim=1).numpy()
    ux_row = ux.mean(dim=1).numpy()
    uy_row = uy.mean(dim=1).numpy()
    ys = np.arange(NY, dtype=float) - 0.5  # physical height above the bottom plane

    # --- load the SC-MCMP diagnostic + sensitivity evidence ---
    sc_ratio = None
    sens = {}
    for path in sorted(os.listdir(args.evidence)):
        if not path.endswith(".json"):
            continue
        with open(os.path.join(args.evidence, path)) as fh:
            data = json.load(fh)
        for arm in data.get("arms", []):
            tag = arm.get("tag", "arm")
            if tag == "sc":
                sc_ratio = arm["spurious_ratio"]
            if tag.startswith("time_") or tag.startswith("g12_"):
                sens[tag] = arm["spurious_ratio"]

    # ---------------- fig 1: field maps -------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    xs = np.arange(NX, dtype=float)
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    im0 = ax[0].pcolormesh(
        X, Y, np.tile(alpha_row, (NX, 1)).T, cmap="viridis", shading="auto", vmin=0.0, vmax=1.0
    )
    ax[0].set_title("order parameter $\\alpha(x,y)$\n(free-energy, 30000 steps)")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    vmax = float(np.abs(uy_row).max())
    im1 = ax[1].pcolormesh(
        X, Y, np.tile(uy_row, (NX, 1)).T, cmap="RdBu_r", shading="auto", vmin=-vmax, vmax=vmax
    )
    ax[1].set_title("transverse velocity $u_y(x,y)$\n(spurious current, round-off floor)")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    ax[2].plot(ys, uy_row, "o-", color="#1f77b4", label="free-energy $u_y$")
    ax[2].axhline(0.0, color="k", lw=0.5)
    ax[2].set_xlabel("$y$ (lattice rows)")
    ax[2].set_ylabel("$u_y$")
    ax[2].set_title("x-averaged $u_y(y)$")
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig1_fields.png"), dpi=DPI)
    plt.close(fig)

    # ---------------- fig 2: u_x profile vs analytic -------------------------
    up_ana = _analytic_profile()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(ys, ux_row, "o-", color="#1f77b4", label="free-energy (R3)")
    ax.plot(ys, up_ana, "--", color="#d62728", label="closed-form two-layer")
    ax.set_xlabel("$y$ (lattice rows)")
    ax.set_ylabel("$u_x$")
    ax.set_title("$u_x(y)$: free-energy vs closed-form two-layer Poiseuille")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig2_profile.png"), dpi=DPI)
    plt.close(fig)

    # ---------------- fig 3: convergence -------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    steps = [s["step"] for s in series]
    ratios = [s["ratio"] for s in series]
    ax.semilogy(steps, ratios, "o-", color="#1f77b4", label="free-energy primary")
    if sc_ratio is not None:
        ax.axhline(sc_ratio, color="#d62728", ls="--", label=f"SC-MCMP diagnostic ({sc_ratio:.3f})")
    ax.axhline(GATE, color="k", ls=":", lw=1.5, label=f"gate {GATE}")
    ax.set_xlabel("step")
    ax.set_ylabel("$\\max|u_y|/\\max|u_x|$")
    ax.set_title("spurious-current ratio vs run horizon")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig3_convergence.png"), dpi=DPI)
    plt.close(fig)

    # ---------------- fig 4: sensitivity -------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    g12s = []
    gvals = []
    for tag, val in sorted(sens.items()):
        if tag.startswith("g12_"):
            g12 = float(tag.split("_")[1])
            g12s.append(abs(g12))
            gvals.append(val)
    if g12s:
        ax.semilogy(g12s, gvals, "o-", color="#d62728", label="SC-MCMP diagnostic")
    ax.axhline(GATE, color="k", ls=":", lw=1.5, label=f"gate {GATE}")
    ax.axhline(
        series[-1]["ratio"],
        color="#1f77b4",
        ls="--",
        label=f"free-energy primary ({series[-1]['ratio']:.1e})",
    )
    ax.set_xlabel("$|G_{12}|$")
    ax.set_ylabel("$\\max|u_y|/\\max|u_x|$")
    ax.set_title("spurious-current ratio vs coupling")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig4_sensitivity.png"), dpi=DPI)
    plt.close(fig)

    print("figures ->", args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
