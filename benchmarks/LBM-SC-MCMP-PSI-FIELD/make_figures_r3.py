#!/usr/bin/env python3
"""Generate figures for the R3 fix (m32316).

Generates:
1. fig_field_r3.png: rho1 field (compositional pseudopotential) at convergence.
2. fig_profile_r3.png: radial profile of rho1 vs the mcmp_laplace reference.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

torch.set_grad_enabled(False)

from tensorlbm.mcmp_verification import simulate_static_droplet  # noqa: E402

# Reference (mcmp_laplace droplet coexistence at G_12=-2.5)
RHO1_LIQ_REF = 0.9314315319061279
RHO1_GAS_REF = 0.1370750218629837
RATIO_REF = RHO1_LIQ_REF / RHO1_GAS_REF

# Coexistence values from a planar slab (used as the IC)
RHO1_LIQ_IC = 0.8821800351142883
RHO2_LIQ_IC = 0.13689187169075012
RHO1_GAS_IC = 0.1368933767080307
RHO2_GAS_IC = 0.882174015045166

G_12 = -2.5
N = 96
R_INIT = 12.0
STEPS = 8000
OUT = Path(__file__).resolve().parent


def main() -> None:
    torch.set_num_threads(8)
    device = torch.device("cpu")

    print("  Running MCMP droplet for figures ...", flush=True)
    result = simulate_static_droplet(
        G_12=G_12,
        n=N,
        radius_init=R_INIT,
        rho1_in=RHO1_LIQ_IC,
        rho2_in=RHO2_LIQ_IC,
        rho1_out=RHO1_GAS_IC,
        rho2_out=RHO2_GAS_IC,
        steps=STEPS,
        tau1=1.0,
        tau2=1.0,
        u_eq="self",
        interface_width=2.0,
        stop_tol=1e-4,
        check_every=250,
        device=device,
    )

    rho1 = result["rho1"].numpy()
    rho2 = result["rho2"].numpy()
    rho_tot = rho1 + rho2

    # Figure 1: rho1 field
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    im0 = axes[0].imshow(rho1, cmap="viridis", origin="lower")
    axes[0].set_title(r"$\rho_1$ (compositional pseudopotential)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(rho2, cmap="viridis", origin="lower")
    axes[1].set_title(r"$\rho_2$")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    im2 = axes[2].imshow(rho_tot, cmap="viridis", origin="lower")
    axes[2].set_title(r"$\rho_{\mathrm{tot}} = \rho_1 + \rho_2$ (nearly uniform)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    fig.suptitle(
        f"MCMP static droplet (G$_{{12}}$={G_12}, n={N}, R$_0$={R_INIT})\n"
        f"converged={result['converged']}, step={result['steps_run']}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig_field_r3.png", dpi=150)
    plt.close(fig)
    print(f"  wrote {OUT / 'fig_field_r3.png'}")

    # Figure 2: radial profile of rho1
    c = N // 2
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    r_max = N / 2
    r_bins = np.linspace(0, r_max, 50)
    rho1_profile = np.zeros(len(r_bins) - 1)
    for i in range(len(r_bins) - 1):
        mask = (r >= r_bins[i]) & (r < r_bins[i + 1])
        if mask.any():
            rho1_profile[i] = rho1[mask].mean()
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r_centers, rho1_profile, "o-", markersize=3, label=r"$\rho_1$ (computed)")
    ax.axhline(RHO1_LIQ_REF, color="r", linestyle="--", label=f"ref rho1_liq={RHO1_LIQ_REF:.4f}")
    ax.axhline(RHO1_GAS_REF, color="b", linestyle="--", label=f"ref rho1_gas={RHO1_GAS_REF:.4f}")
    ax.set_xlabel("radius (lattice units)")
    ax.set_ylabel(r"$\rho_1$")
    ax.set_title("Radial profile of compositional pseudopotential rho1")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_profile_r3.png", dpi=150)
    plt.close(fig)
    print(f"  wrote {OUT / 'fig_profile_r3.png'}")

    # Save profile data for the report
    profile_data = {
        "r_centers": r_centers.tolist(),
        "rho1_profile": rho1_profile.tolist(),
        "rho1_liq_ref": RHO1_LIQ_REF,
        "rho1_gas_ref": RHO1_GAS_REF,
    }
    (OUT / "fig_data_r3.json").write_text(json.dumps(profile_data, indent=2))
    print(f"  wrote {OUT / 'fig_data_r3.json'}")


if __name__ == "__main__":
    main()
