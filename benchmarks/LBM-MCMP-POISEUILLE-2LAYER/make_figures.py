"""Figures for benchmark LBM-MCMP-POISEUILLE-2LAYER (report item 4).

Two panels:
  1. x-averaged mixture velocity profile u_mix(y) vs the closed-form
     two-layer solutions under the half-way (verified) and cell-centre
     (design) wall conventions -- the comparison curve that decides the
     verdict.
  2. u_x field (mixture) over the channel cross-section (ny x nx), the
     field cloud that shows the stratified two-layer structure.

Outputs PNGs into ``artifacts/`` (not pushed to GitHub).
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_poiseuille,
    wall_conventions,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REC = json.load(open(os.path.join(HERE, "..", "..", "runs", "mcmp_poiseuille_ny33.json")))


def main() -> None:
    os.makedirs(os.path.join(HERE, "..", "..", "artifacts", "mcmp_poiseuille_ny33"), exist_ok=True)
    outdir = os.path.join(HERE, "..", "..", "artifacts", "mcmp_poiseuille_ny33")

    ny = REC["case"]["ny"]
    half = REC["case"]["half"]
    G_x = REC["case"]["G_x"]
    tau_lower, tau_upper = REC["case"]["tau_lower"], REC["case"]["tau_upper"]
    rho_h, rho_l = REC["case"]["rho_heavy"], REC["case"]["rho_light"]

    sim = np.array(REC["run"]["u_profile_mix"])
    y = np.arange(ny)

    # --- panel 1: profile vs analytic references ---------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(y, sim, "o-", ms=4, lw=1.2, label="LBM u_mix (sim, ny=33)")
    for tag, conv in wall_conventions(ny).items():
        for rule in ("component", "mixture"):
            nu_lo, nu_up = layer_viscosities(tau_lower, tau_upper, rho_h, rho_l, rule)
            ana = layered_poiseuille(ny, conv["h"], G_x, nu_lo, nu_up, H=conv["H"])
            prof = np.array(ana["profile"])
            ls = "--" if tag == "halfway" else ":"
            lw = 1.6 if (tag == "halfway" and rule == "component") else 1.0
            ax.plot(y, prof, ls, lw=lw, alpha=0.85,
                    label=f"analytic {tag}/{rule}")
    ax.axvline(half, color="k", lw=0.8, alpha=0.5, label=f"interface y={half}")
    ax.set_xlabel("lattice row y")
    ax.set_ylabel("u_mix (lattice units)")
    ax.set_title("Two-layer stratified Poiseuille: LBM vs closed-form")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "profile_comparison.png"), dpi=150)
    plt.close(fig)

    # --- panel 2: u_x field (mixture) --------------------------------------
    # Reconstruct the 2D field from the x-averaged profile (flow is
    # x-periodic and uniform in x by symmetry; nx=4).
    nx = REC["case"]["nx"]
    field = np.tile(sim[:, None], (1, nx))
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(field.T, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xlabel("lattice row y")
    ax.set_ylabel("x (periodic)")
    ax.set_title("u_mix field, ny=33 x nx=4 (x-averaged)")
    cb = fig.colorbar(im, ax=ax, label="u_mix")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "field_cloud.png"), dpi=150)
    plt.close(fig)

    print("figures written to", outdir)


if __name__ == "__main__":
    main()
