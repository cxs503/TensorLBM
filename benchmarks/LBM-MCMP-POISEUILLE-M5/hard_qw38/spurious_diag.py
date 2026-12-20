#!/usr/bin/env python3
"""Diagnostic: capture the final-step uy (spurious) profile for the M=5 case.

Re-implements the A-arm loop (identical solver calls to run_sweep.run_case) so
we can record the per-component and mixture uy profiles at the final step and
locate the spurious current (interface vs bulk).  No solver changes.
"""

from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import (  # noqa: E402
    _init_fields,
)
from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.d2q9 import macroscopic  # noqa: E402
from tensorlbm.multiphase import collide_sc_two_component  # noqa: E402
from tensorlbm.solver import stream  # noqa: E402


@torch.no_grad()
def main():
    ny, nx, half = 33, 4, 16
    tau_lower, tau_upper = 1.0, 3.0
    G_x, G_12 = 5e-5, -2.5
    steps = 30000
    f1, f2, _, _ = _init_fields(ny, nx, half, 0.7, 0.3, 3.0, False)
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True
    for step in range(1, steps + 1):
        f1, f2 = collide_sc_two_component(
            f1,
            f2,
            G_12=G_12,
            tau1=tau_lower,
            tau2=tau_upper,
            gx=G_x,
            solid_mask=wall,
            u_eq="viscous",
            force_scheme="guo",
            wall_mode="dry",
            sc_form="standard",
        )
        f1, f2 = stream(f1), stream(f2)
        f1, f2 = bounce_back_cells(f1, wall), bounce_back_cells(f2, wall)
    r1, ux1, uy1 = macroscopic(f1)
    r2, ux2, uy2 = macroscopic(f2)
    rho_tot = torch.clamp(r1 + r2, min=1e-12)
    u_mix = (r1 * ux1 + r2 * ux2) / rho_tot
    uy_mix = (r1 * uy1 + r2 * uy2) / rho_tot
    prof = lambda x: x.mean(dim=1)
    uy1p, uy2p, uymixp = prof(uy1), prof(uy2), prof(uy_mix)
    upmixp = prof(u_mix)
    jmax = int(uymixp[1:-1].abs().argmax()) + 1
    out = dict(
        uy1=uy1p.tolist(),
        uy2=uy2p.tolist(),
        uy_mix=uymixp.tolist(),
        u_mix=upmixp.tolist(),
        argmax_uy_mix_row=jmax,
        spurious_mix=float(uymixp[1:-1].abs().max()),
        spurious_percomp=float(max(uy1p[1:-1].abs().max(), uy2p[1:-1].abs().max())),
        u_max_mix=float(u_mix[1:-1].abs().max()),
        Q_mix=float(upmixp.sum()),
    )
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=2))
    print("uy_mix profile (row: value):")
    for j, v in enumerate(out["uy_mix"]):
        print("  %2d: % .6e" % (j, v))
    with open("spurious_diag.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
