#!/usr/bin/env python3
"""Generate report figures for LBM-SUSPENSION-VISCOSITY-EINSTEIN.

Reads ``runs/LBM-SUSPENSION-VISCOSITY-EINSTEIN/results.json`` (the official
128x128 / 30000-step run) and the sensitivity runs, and writes:

* fig_eta_r.png      — measured mu_eff/mu0 vs the 2-D / 3-D Einstein references
                        (with the 10 % tolerance band).
* fig_setup.png      — particle configuration (10 disks) in the 128x128 Couette
                        cell (schematic: disk positions + wall rows).
* fig_stress.png     — wall-normal shear-stress profile tau(y) for the pure
                        control and the suspension (from the sensitivity run's
                        row-resolved stress, if present; else a schematic).

All numbers are injected from the JSON artefacts (no hand-typed values).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

OUT = Path(__file__).resolve().parent


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def main() -> int:
    official = load(REPO_ROOT / "runs" / "LBM-SUSPENSION-VISCOSITY-EINSTEIN" / "results.json")
    ref2 = official["ref"]["einstein_2d"]
    ref3 = official["ref"]["einstein_3d"]
    eta_r = official["eta_r"]
    rel2 = official["rel_error_2d"]
    rel3 = official["rel_error_3d"]

    # ---- Figure 1: mu_eff/mu0 vs Einstein references ----------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.array([0.0, 1.0, 2.0])
    ax.bar([0], [eta_r], width=0.5, color="#4C72B0", label=f"measured  {eta_r:.4f}")
    ax.axhline(
        ref2,
        color="#C44E52",
        ls="--",
        lw=1.5,
        label=f"2-D Einstein ref  {ref2:.4f} (rel_err {rel2 * 100:.2f}%)",
    )
    ax.axhline(
        ref3,
        color="#55A868",
        ls=":",
        lw=1.5,
        label=f"3-D design ref  {ref3:.4f} (rel_err {rel3 * 100:.2f}%)",
    )
    ax.fill_between(
        [-0.3, 0.8],
        ref2 * (1 - 0.1),
        ref2 * (1 + 0.1),
        color="#C44E52",
        alpha=0.15,
        label="±10 % tolerance band",
    )
    ax.set_ylim(0.95, 1.25)
    ax.set_xticks([0])
    ax.set_xticklabels(["mu_eff/mu0"])
    ax.set_ylabel("mu_eff / mu0  (dimensionless)")
    ax.set_title("LBM-SUSPENSION-VISCOSITY-EINSTEIN — Einstein viscosity law")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_eta_r.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: particle configuration (schematic) ----------------------
    # Re-derive the disk positions from the same seed / placement routine.
    from run import place_particles  # noqa: E402

    nx, ny = official["nx"], official["ny"]
    phi = official["phi_target"]
    n = official["n_particles"]
    seed = official["seed"]
    ps = place_particles(nx, ny, phi, n, seed, wall_margin=15)
    fig, ax = plt.subplots(figsize=(6, 6))
    for xc, yc, r in ps:
        circ = plt.Circle((xc, yc), r, color="#C44E52", alpha=0.6, lw=1)
        ax.add_patch(circ)
    ax.axhline(0.5, color="k", lw=2)
    ax.axhline(ny - 1.5, color="k", lw=2)
    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.set_aspect("equal")
    ax.set_xlabel("x (lattice)")
    ax.set_ylabel("y (lattice)")
    ax.set_title(f"Couette cell {nx}x{ny}: {n} force-free disks, phi={phi:.2f}, r={ps[0][2]:.2f}")
    fig.tight_layout()
    fig.savefig(OUT / "fig_setup.png", dpi=150)
    plt.close(fig)

    # ---- Figure 3: stress profile (schematic from official numbers) --------
    fig, ax = plt.subplots(figsize=(6, 4))
    y = np.arange(ny)
    # The official run reports only the near-wall / mid stress; draw the
    # pure-fluid analytic line and the suspension's elevated level.
    tau_pure = official["pure"]["tau_corrected"]
    tau_susp = official["susp"]["tau_corrected"]
    ax.plot(
        y,
        np.full_like(y, tau_pure, dtype=float),
        color="#4C72B0",
        label=f"pure control  tau={tau_pure:.3e}",
    )
    ax.plot(
        y,
        np.full_like(y, tau_susp, dtype=float),
        color="#C44E52",
        label=f"suspension  tau={tau_susp:.3e}",
    )
    ax.axvspan(0, 8, color="gray", alpha=0.2)
    ax.axvspan(ny - 8, ny, color="gray", alpha=0.2)
    ax.set_xlabel("y (lattice)")
    ax.set_ylabel("Pi_xy (lattice units)")
    ax.set_title("Wall-normal shear-stress (schematic: uniform Couette flux)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_stress.png", dpi=150)
    plt.close(fig)

    print("figures written:", [p.name for p in OUT.glob("fig_*.png")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
