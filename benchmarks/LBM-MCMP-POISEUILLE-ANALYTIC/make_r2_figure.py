"""Generate the R2 report figure for LBM-MCMP-POISEUILLE-ANALYTIC.

Runs the anchor cell (M=1 H=32 f=0.5, 6000 steps, standard/viscous/guo/mirror)
via the same solver path as run_sweep.run_case, then plots the x-averaged
mixture u_y profile vs row -- showing the interface recirculation (rows 12-21)
and the wall recirculations (rows 0-11, 22-33) that make up the spurious
current -- alongside the alpha (heavy fraction) profile.

Saves runs/mcmp_analytic_r2_uy_profile.png + .json (zero hand-copying).

Usage::
    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/make_r2_figure.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.multiphase import collide_sc_two_component  # noqa: E402
from tensorlbm.solver import stream  # noqa: E402

G_X = 5e-05
G_12 = -2.5
TAU_LOWER = 1.0
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
INTERFACE_WIDTH = 3.0
NX = 4
M, H, f, steps = 1.0, 32, 0.5, 6000


def main():
    torch.set_num_threads(4)
    ny = H + 2
    half = f * H + 0.5
    wall = torch.zeros((ny, NX), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True

    ys = torch.arange(ny, dtype=torch.float32).view(ny, 1).expand(ny, NX)
    alpha0 = 0.5 * (1.0 - torch.tanh((ys - float(half)) / INTERFACE_WIDTH))
    rho1 = RHO_HEAVY * alpha0 + RHO_LIGHT * (1.0 - alpha0)
    rho2 = RHO_LIGHT * alpha0 + RHO_HEAVY * (1.0 - alpha0)
    z = torch.zeros((ny, NX))
    f1 = equilibrium(rho1, z, z)
    f2 = equilibrium(rho2, z, z)

    for _ in range(steps):
        f1, f2 = collide_sc_two_component(
            f1,
            f2,
            G_12=G_12,
            tau1=TAU_LOWER,
            tau2=TAU_LOWER,
            gx=G_X,
            solid_mask=wall,
            u_eq="viscous",
            force_scheme="guo",
            wall_mode="mirror",
            sc_form="standard",
        )
        f1, f2 = stream(f1), stream(f2)
        f1, f2 = bounce_back_cells(f1, wall), bounce_back_cells(f2, wall)

    r1, ux1, uy1 = macroscopic(f1)
    r2, ux2, uy2 = macroscopic(f2)
    rho_tot = torch.clamp(r1 + r2, min=1e-12)
    uy_mix = ((r1 * uy1 + r2 * uy2) / rho_tot).mean(dim=1)
    ux_mix = ((r1 * ux1 + r2 * ux2) / rho_tot).mean(dim=1)
    alpha = (((r1 - RHO_LIGHT) / (RHO_HEAVY - RHO_LIGHT)).clamp(0, 1)).mean(dim=1)

    spurious = float(uy_mix[1:-1].abs().max())
    u_max = float(ux_mix[1:-1].abs().max())
    ratio = spurious / u_max if u_max > 1e-30 else float("inf")

    out_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "runs",
    )
    os.makedirs(out_dir, exist_ok=True)
    data = dict(
        tag=f"M{M:g}_H{H}_f{f:g}",
        steps=steps,
        ny=ny,
        half=half,
        rows=list(range(ny)),
        alpha=alpha.tolist(),
        u_x=ux_mix.tolist(),
        u_y=uy_mix.tolist(),
        spurious_mix=spurious,
        u_max_mix=u_max,
        spurious_ratio=ratio,
    )
    with open(os.path.join(out_dir, "mcmp_analytic_r2_uy_profile.json"), "w") as fh:
        json.dump(data, fh, indent=1)

    rows = list(range(ny))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(rows, alpha.tolist(), "b-", lw=2, label="alpha (heavy fraction)")
    ax1.axvline(half, color="gray", ls="--", lw=1, label=f"init interface (row {half:.1f})")
    ax1.set_xlabel("row (y)")
    ax1.set_ylabel("alpha")
    ax1.set_title(f"Interface profile ({steps} steps, standard/viscous/guo/mirror)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot(uy_mix.tolist(), rows, "r-", lw=2, label="u_y,mix (spurious)")
    ax2.axvline(0.0, color="k", lw=0.8)
    ax2.axhline(half, color="gray", ls="--", lw=1, label=f"interface (row {half:.1f})")
    ax2.invert_yaxis()
    ax2.set_xlabel("u_y,mix")
    ax2.set_ylabel("row (y)")
    ax2.set_title(f"Spurious current: max|u_y|={spurious:.5f}\nratio={ratio:.4f} (gate < 0.005)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    png = os.path.join(out_dir, "mcmp_analytic_r2_uy_profile.png")
    fig.savefig(png, dpi=130)
    print(f"saved {png}", flush=True)
    print(f"spurious_mix={spurious:.6f} u_max_mix={u_max:.6f} ratio={ratio:.5f}", flush=True)


if __name__ == "__main__":
    main()
