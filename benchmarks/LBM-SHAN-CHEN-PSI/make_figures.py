#!/usr/bin/env python3
"""Figure generator for benchmark LBM-SHAN-CHEN-PSI.

Produces (into ``benchmarks/LBM-SHAN-CHEN-PSI/figures/``):

1. ``psi_field_R25.png`` -- 2-D pseudopotential field ``psi = 1-exp(-rho)``
   cloud for the R=25 static droplet (the quantity named in the anchor).
2. ``psi_radial_profile.png`` -- radial psi profile (simulated vs the
   analytic ``psi_exp`` reference built from the verified coexistence
   densities), with the 2 % tolerance band.
3. ``density_ratio_vs_R.png`` -- measured coexistence density ratio vs the
   verified reference ``12.26`` (laplace_droplet), per radius.

All numbers are read from ``results.json`` (zero hand-copy); the field
cloud re-runs the R=25 droplet through the same ``run.py`` code path.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

# reuse the benchmark runner (same code path, no re-implementation)
_RUN = _REPO / "benchmarks" / "LBM-SHAN-CHEN-PSI" / "run.py"
_spec = importlib.util.spec_from_file_location("lbm_shan_chen_psi_runner", _RUN)
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)

from tensorlbm.multiphase import psi_exp  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    results = json.loads((Path(__file__).resolve().parent / "results.json").read_text())
    ref = results["reference"]
    runs = results["runs"]

    # ---- 1. psi field cloud (re-run R=25 through the same code path) ----
    dev = torch.device("cpu")
    torch.set_num_threads(8)
    R25 = [r for r in runs if r["R_init"] == 25.0][0]
    L = int(R25["L"])
    rho0 = _run.init_rho(2, L, 25.0, dev)
    zero = torch.zeros_like(rho0)
    f = _run.equilibrium(rho0, zero, zero)
    with torch.no_grad():
        for _ in range(int(R25["step"])):
            f = _run.stream(
                _run.collide_sc_single_component(f, G=_run.G_LIB, tau=_run.TAU, psi_fn=psi_exp)
            )
    rho = f.sum(dim=0).numpy()
    psi = psi_exp(torch.from_numpy(rho)).numpy()

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(psi, origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_title("Pseudopotential field $\\psi(\\rho)=1-e^{-\\rho}$ (R=25 droplet)")
    ax.set_xlabel("x [lattice]")
    ax.set_ylabel("y [lattice]")
    cb = fig.colorbar(im, ax=ax, label="$\\psi$")
    # droplet boundary at the measured R_eq
    theta = np.linspace(0, 2 * np.pi, 200)
    cx = cy = L / 2.0
    ax.plot(
        cx + R25["R_eq"] * np.cos(theta),
        cy + R25["R_eq"] * np.sin(theta),
        "w--",
        lw=1.2,
        label=f"$R_{{eq}}$={R25['R_eq']:.2f}",
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "psi_field_R25.png", dpi=150)
    plt.close(fig)

    # ---- 2. radial psi profile (simulated vs analytic reference) ----
    rr = np.sqrt((np.arange(L)[:, None] - L / 2.0) ** 2 + (np.arange(L)[None, :] - L / 2.0) ** 2)
    r_bins = np.linspace(0, L / 2.0 - 1, 60)
    psi_rad = []
    for r0 in r_bins:
        m = (rr >= r0 - 0.5707) & (rr < r0 + 0.5)
        psi_rad.append(psi[m].mean() if m.any() else np.nan)
    psi_rad = np.array(psi_rad)
    # analytic reference: tanh density profile with verified coexistence
    rho_ref = ref["rho_v"] + 0.5 * (ref["rho_l"] - ref["rho_v"]) * (
        1.0 + np.tanh((R25["R_eq"] - r_bins) / _run.W_INT)
    )
    psi_ref = 1.0 - np.exp(-rho_ref)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot(r_bins, psi_rad, "o-", ms=3, lw=1.2, label="simulated $\\psi$ (radial mean)")
    ax.plot(r_bins, psi_ref, "r--", lw=1.5, label="analytic $\\psi_{exp}$ reference")
    ax.axhline(ref["psi_l"], color="k", ls=":", lw=0.8, label=f"$\\psi_l$={ref['psi_l']:.4f}")
    ax.axhline(ref["psi_g"], color="k", ls=":", lw=0.8, label=f"$\\psi_g$={ref['psi_g']:.4f}")
    ax.set_xlabel("r [lattice]")
    ax.set_ylabel("$\\psi$")
    ax.set_title("Radial pseudopotential profile (R=25)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "psi_radial_profile.png", dpi=150)
    plt.close(fig)

    # ---- 3. density ratio vs radius ----
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    Rs = [r["R_init"] for r in runs]
    ratios = [r["density_ratio"] for r in runs]
    ax.plot(Rs, ratios, "o-", lw=1.5, label="measured $\\rho_{in}/\\rho_{out}$")
    ax.axhline(
        ref["density_ratio"],
        color="r",
        ls="--",
        lw=1.5,
        label=f"reference {ref['density_ratio']:.3f}",
    )
    # 2% tolerance band
    ax.fill_between(
        Rs,
        ref["density_ratio"] * 0.98,
        ref["density_ratio"] * 1.02,
        color="r",
        alpha=0.12,
        label="±2% tolerance",
    )
    ax.set_xlabel("$R_{init}$ [lattice]")
    ax.set_ylabel("density ratio $\\rho_{in}/\\rho_{out}$")
    ax.set_title("Coexistence density ratio vs reference")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "density_ratio_vs_R.png", dpi=150)
    plt.close(fig)

    print(f"figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
