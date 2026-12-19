#!/usr/bin/env python3
"""Generate report figures for benchmark LBM-IB3D-MDF-SPH-RE200-D12.

Reads the physics JSON (history) and the final field .npy; writes PNGs to the
benchmark figures/ dir. All numbers are read from the artifacts (no hand-typing).

Usage:
    python3 make_figures.py --phy <physics.json> --field <field_final.npy>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

REF = 0.8056146866904639  # Schiller-Naumann at Re=200 (spec, independently recomputed)
TOL = 0.08


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phy", type=Path, required=True, help="physics JSON artifact")
    ap.add_argument("--field", type=Path, required=True, help="final field .npy (rho,ux,uy,uz)")
    args = ap.parse_args()

    d = json.loads(args.phy.read_text())
    hist = d["history"]
    res = d["results"]
    par = d["parameters"]
    steps = [h["step"] for h in hist]
    cd_drive = [h["cd_drive"] for h in hist]
    cd_marker = [h["cd_marker"] for h in hist]
    slip = [h["slip_residual"] for h in hist]
    grid = par["grid_zyx"]
    D = par["diameter"]
    title_grid = f"{grid[0]}x{grid[1]}x{grid[2]}, D={D:.0f}, Re={par['reynolds_target']:.0f}"

    # ---- Fig 1: Cd history, both calibers vs reference band
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        steps,
        cd_drive,
        "o-",
        ms=3,
        lw=1.2,
        color="tab:blue",
        label="Cd_drive (box momentum balance)",
    )
    ax.plot(
        steps,
        cd_marker,
        "s-",
        ms=3,
        lw=1.0,
        alpha=0.7,
        color="tab:red",
        label="Cd_marker (IB reaction force)",
    )
    ax.axhline(REF, color="k", ls="--", lw=1.5, label=f"S-N ref = {REF:.4f}")
    ax.axhspan(
        REF * (1 - TOL),
        REF * (1 + TOL),
        color="green",
        alpha=0.12,
        label=f"\u00b1{TOL * 100:.0f}% band",
    )
    ax.set_xlabel("LBM step")
    ax.set_ylabel("Drag coefficient Cd")
    ax.set_title(f"LBM-IB3D-MDF-SPH-RE200-D12: Cd history ({title_grid})")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_cd_history.png", dpi=120)
    plt.close(fig)

    # ---- Fig 2: slip residual history
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, slip, "-", lw=1.0, color="tab:purple")
    ax.set_xlabel("LBM step")
    ax.set_ylabel("Slip residual (norm / initial scale)")
    ax.set_title(f"MDF slip residual ({title_grid})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_slip_residual.png", dpi=120)
    plt.close(fig)

    # ---- Fig 3: midplane velocity field
    field = np.load(args.field)
    rho, ux, uy, uz = field
    nz, ny, nx = ux.shape
    mid = ny // 2
    u_mag = np.sqrt(ux[mid] ** 2 + uy[mid] ** 2 + uz[mid] ** 2)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(u_mag, origin="lower", aspect="auto", cmap="viridis", extent=[0, nx, 0, nz])
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("z (cells)")
    ax.set_title(f"Midplane (y={mid}) |u| ({title_grid})")
    fig.colorbar(im, ax=ax, label="|u| (lattice units)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_velocity_midplane.png", dpi=120)
    plt.close(fig)

    print(f"figures written to {FIG}")
    print(
        f"  cd_drive_mean={res['cd_drive_mean']:.4f} "
        f"cd_marker_mean={res['cd_marker_mean']:.4f} ref={REF:.4f}"
    )


if __name__ == "__main__":
    main()
