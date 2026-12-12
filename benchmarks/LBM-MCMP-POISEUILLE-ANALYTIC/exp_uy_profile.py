"""Confirm the spatial source of the spurious u_y on the anchor cell
(M=1, H=32, f=0.5, baseline standard/viscous/guo).  Runs the solver loop
directly (same path as run_sweep.run_case) and prints the x-averaged
mixture u_y profile vs row index, so we can see whether the max|u_y| sits at
the interface (Shan-Chen flat-interface artifact) or at the walls
(bounce-back artifact).

Usage::
    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/exp_uy_profile.py
"""

from __future__ import annotations

import os
import sys

import torch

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

    for step in range(1, steps + 1):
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
    uy_mix = (r1 * uy1 + r2 * uy2) / rho_tot
    ux_mix = (r1 * ux1 + r2 * ux2) / rho_tot
    alpha = ((r1 - RHO_LIGHT) / (RHO_HEAVY - RHO_LIGHT)).clamp(0, 1)

    uy_prof = uy_mix.mean(dim=1)
    ux_prof = ux_mix.mean(dim=1)
    al_prof = alpha.mean(dim=1)
    jmax = int(uy_prof[1:-1].abs().argmax().item()) + 1
    print(
        f"ny={ny}  max|u_y|={uy_prof[1:-1].abs().max().item():.6f} at row {jmax} "
        f"(interface ~row {half:.1f}, walls at rows 0 and {ny - 1})"
    )
    print("row  alpha   u_x_mix     u_y_mix")
    for j in range(ny):
        mark = "  <-- max|u_y|" if j == jmax else ""
        print(
            f"{j:3d}  {al_prof[j].item():.4f}  {ux_prof[j].item():+.6f}  "
            f"{uy_prof[j].item():+.7f}{mark}"
        )


if __name__ == "__main__":
    main()
