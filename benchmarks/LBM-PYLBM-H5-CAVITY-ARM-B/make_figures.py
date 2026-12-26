#!/usr/bin/env python3
"""Generate report figures for LBM-PYLBM-H5-CAVITY-ARM-B (R2).

Runs the identical 3000-step scored recipe, saves the full velocity field,
and produces:
  fig1_velocity_field.png  - |u| contour + streamlines (3000 steps)
  fig2_v_centreline.png    - v centre-line vs Ghia 1982 (scored metric)
  fig3_u_centreline.png    - u centre-line vs Ghia 1982 (diagnostic)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm.d2q9 import OPPOSITE, equilibrium, macroscopic  # noqa: E402
from tensorlbm.lid_driven_cavity import (  # noqa: E402
    GHIA_RE100,
    cavity_wall_planes,
    centreline_coordinates_between,
    zou_he_moving_lid,
)
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

B = Path(__file__).resolve().parent


def main():
    nx = ny = 65
    u_lid = 0.06
    re = 100.0
    tau = 3.0 * u_lid * nx / re + 0.5
    steps = 3000

    rho0 = torch.ones((ny, nx))
    u0 = torch.zeros((ny, nx))
    f = equilibrium(rho0, u0, u0)
    wall_mask = torch.zeros((ny, nx), dtype=torch.bool)
    wall_mask[0, :] = True
    wall_mask[:, 0] = True
    wall_mask[:, -1] = True

    def _step(f):
        f_pre = f
        f = collide_bgk(f, tau=tau)
        f = torch.where(wall_mask.unsqueeze(0), f_pre[OPPOSITE], f)
        f = stream(f)
        return zou_he_moving_lid(f, u_lid)

    for step in range(1, steps + 1):
        f = _step(f)

    rho, ux, uy = macroscopic(f)
    ux_np = ux.detach().cpu().numpy()
    uy_np = uy.detach().cpu().numpy()
    speed = np.sqrt(ux_np**2 + uy_np**2)

    planes = cavity_wall_planes(nx, ny)
    x_pos = np.asarray(centreline_coordinates_between(nx, planes["x_lower"], planes["x_upper"]))
    y_pos = np.asarray(centreline_coordinates_between(ny, planes["y_lower"], planes["y_upper"]))
    v_cl = uy_np[ny // 2, :] / u_lid
    u_cl = ux_np[:, nx // 2] / u_lid

    # ---- fig 1: velocity field ----
    fig, ax = plt.subplots(figsize=(6, 6))
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    cs = ax.contourf(X, Y, speed, levels=30, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="|u| (lattice units)")
    ax.set_title(
        f"Lid-driven cavity Re=100, 65x65, {steps} steps\n(D2Q9 BGK, tau={tau:.3f}, u_lid={u_lid})"
    )
    ax.set_xlabel("x (nodes)")
    ax.set_ylabel("y (nodes)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(B / "fig1_velocity_field.png", dpi=85)
    plt.close(fig)

    # ---- fig 2: v centre-line vs Ghia (scored) ----
    ref_x = np.asarray(GHIA_RE100["x"], dtype=float)
    ref_v = np.asarray(GHIA_RE100["v"], dtype=float)
    v_gi = np.interp(ref_x, x_pos, v_cl)
    rmse_v = float(np.sqrt(np.mean((v_gi - ref_v) ** 2)))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_pos, v_cl, "-", lw=2, label="TensorLBM 3000 steps (this work)")
    ax.plot(ref_x, ref_v, "o", ms=6, label="Ghia et al. (1982) Table II")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("x / L")
    ax.set_ylabel("v / u_lid")
    ax.set_title(
        f"Horizontal centre-line v (y=0.5), Re=100\nRMSE = {rmse_v:.5f}  (ledger ref 0.012494)"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(B / "fig2_v_centreline.png", dpi=85)
    plt.close(fig)

    # ---- fig 3: u centre-line vs Ghia (diagnostic) ----
    ref_y = np.asarray(GHIA_RE100["y"], dtype=float)
    ref_u = np.asarray(GHIA_RE100["u"], dtype=float)
    u_gi = np.interp(ref_y, y_pos, u_cl)
    rmse_u = float(np.sqrt(np.mean((u_gi - ref_u) ** 2)))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(u_cl, y_pos, "-", lw=2, label="TensorLBM 3000 steps (this work)")
    ax.plot(ref_u, ref_y, "o", ms=6, label="Ghia et al. (1982) Table II")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("u / u_lid")
    ax.set_ylabel("y / L")
    ax.set_title(
        f"Vertical centre-line u (x=0.5), Re=100\nRMSE = {rmse_u:.5f}  (diagnostic, no scored ref)"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(B / "fig3_u_centreline.png", dpi=85)
    plt.close(fig)

    # save field + centre-lines for the report
    out = {
        "steps": steps,
        "tau": tau,
        "u_lid": u_lid,
        "nx": nx,
        "rmse_v_3000": rmse_v,
        "rmse_u_3000": rmse_u,
        "v_cl": [round(float(x), 8) for x in v_cl],
        "v_x": [round(float(x), 8) for x in x_pos],
        "u_cl": [round(float(x), 8) for x in u_cl],
        "u_y": [round(float(x), 8) for x in y_pos],
        "ghia_x": [round(float(x), 8) for x in ref_x],
        "ghia_v": [round(float(x), 8) for x in ref_v],
        "ghia_y": [round(float(x), 8) for x in ref_y],
        "ghia_u": [round(float(x), 8) for x in ref_u],
    }
    (B / "field_3000.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(B / "field_3000.npz", ux=ux_np, uy=uy_np, speed=speed)
    print(f"rmse_v_3000={rmse_v:.6f} rmse_u_3000={rmse_u:.6f}")
    print("wrote fig1/fig2/fig3 + field_3000.json/npz")


if __name__ == "__main__":
    main()
