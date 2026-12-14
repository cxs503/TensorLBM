#!/usr/bin/env python3
"""Generate preliminary report figures for LBM-CYL-DRAG-RE100 from the
short-test checkpoint (step 6000, cj11538).  Reads the checkpoint and writes
docs/m32166/figs/{field_vort.png, cd_cl_time.png}.

Usage:  python3 docs/m32166/make_prelim_figs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "src")
from tensorlbm.d2q9 import macroscopic

CKPT = Path("runs/LBM-CYL-DRAG-RE100-test/checkpoint.npz")
OUT = Path("docs/m32166/figs")
D, u_in = 32, 0.05
q_dyn = 0.5 * u_in * u_in * D


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ck = np.load(CKPT)
    step = int(ck["step"])
    f = torch.from_numpy(ck["f"].astype(np.float32))
    fx = np.asarray(ck["fx"], dtype=np.float64)
    fy = np.asarray(ck["fy"], dtype=np.float64)

    # --- Cd/Cl time series ---
    cd = fx / q_dyn
    cl = fy / q_dyn
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(np.arange(1, len(cd) + 1), cd, lw=0.8, label="Cd")
    ax.plot(np.arange(1, len(cl) + 1), cl, lw=0.8, label="Cl")
    ax.axhline(1.38, color="k", ls="--", lw=1, label="Roshko Cd=1.38")
    ax.set_xlabel("step")
    ax.set_ylabel("Cd / Cl")
    ax.set_title(f"Cd/Cl history (step {step}, MRT+sponge)")
    ax.legend()
    ax.set_xlim(0, len(cd))
    fig.tight_layout()
    fig.savefig(OUT / "cd_cl_time.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT / 'cd_cl_time.png'}")

    # --- vorticity field (zoom to cylinder + near wake) ---
    rho, ux, uy = macroscopic(f)
    ux = ux.numpy()
    uy = uy.numpy()
    dvdx = np.gradient(uy, axis=1)
    dudy = np.gradient(ux, axis=0)
    vort = dvdx - dudy
    x_cyl, y_cyl = 10.0 * D, ux.shape[0] / 2.0
    x0, x1 = int(x_cyl - 4 * D), int(x_cyl + 12 * D)
    y0, y1 = int(y_cyl - 4 * D), int(y_cyl + 4 * D)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(ux.shape[1], x1), min(ux.shape[0], y1)
    fig, ax = plt.subplots(figsize=(8, 4))
    vmax = max(1e-12, np.abs(vort[y0:y1, x0:x1]).max())
    im = ax.pcolormesh(
        np.arange(x0, x1),
        np.arange(y0, y1),
        vort[y0:y1, x0:x1],
        shading="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    ax.add_patch(plt.Circle((x_cyl, y_cyl), D / 2, color="k", zorder=5))
    ax.set_xlabel("x (lattice)")
    ax.set_ylabel("y (lattice)")
    ax.set_title(f"Vorticity field (step {step}, MRT+sponge)")
    fig.colorbar(im, ax=ax, label="vorticity")
    fig.tight_layout()
    fig.savefig(OUT / "field_vort.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT / 'field_vort.png'}")


if __name__ == "__main__":
    main()
