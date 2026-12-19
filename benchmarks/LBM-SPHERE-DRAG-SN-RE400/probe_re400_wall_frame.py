#!/usr/bin/env python3
"""Quick local probe: BFL laboratory vs wall frame at Re=400 (D=8, 200 steps).

Tests whether the 'wall' frame (total - transparent background) recovers a
different Cd than the 'laboratory' frame at Re=400.  The verified Re=200/1000
registers use the laboratory frame; the m33166 Re=400 run (laboratory) is -25%.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.bfl_common import (
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import bounce_back_cells_3d, far_field_bc_3d
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.interpolated_bc import compute_q_sphere
from tensorlbm.momentum_exchange import momentum_exchange_wet_node
from tensorlbm.solver3d import collide_bgk3d, correct_mass3d, stream3d_roll


def cd_ref(re):
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_sphere_solid(nx, ny, nz, cx, cy, cz, r, dev):
    z = torch.arange(nz, dtype=torch.float32, device=dev) + 0.5
    y = torch.arange(ny, dtype=torch.float32, device=dev) + 0.5
    x = torch.arange(nx, dtype=torch.float32, device=dev) + 0.5
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) < r * r


def main():
    torch.set_num_threads(8)
    D, Re, u_in, steps = 8, 400, 0.05, 200
    R = D / 2.0
    nu = u_in * D / Re
    tau = 0.5 + 3.0 * nu
    nx, ny, nz = int(8 * D), int(7 * D), int(7 * D)
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    solid = build_sphere_solid(nx, ny, nz, cx, cy, cz, R, torch.device("cpu"))
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, torch.device("cpu"))
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    del bfl_mask, bfl_q

    ones = torch.ones(nz, ny, nx, dtype=torch.float32)
    f = equilibrium3d(
        ones,
        torch.full((nz, ny, nx), u_in, dtype=torch.float32),
        torch.zeros(nz, ny, nx, dtype=torch.float32),
        torch.zeros(nz, ny, nx, dtype=torch.float32),
        device=torch.device("cpu"),
    )
    target_mass = float(f.sum().item())
    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = lambda f: far_field_bc_3d(f, u_in, bc_config=bc_config)
    A = math.pi * R * R
    dpS = 0.5 * u_in**2 * A

    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        f = collide_bgk3d(f, tau=tau)
        f = bounce_back_cells_3d(f, solid)
        f_pre = f.clone()
        f = stream3d_roll(f)
        f = far_field_fn(f)
        fwet = momentum_exchange_wet_node(f, solid)
        flab, _ = bfl_force_ledger_sparse(f, f_pre, links, force_frame="laboratory")
        fwall, _ = bfl_force_ledger_sparse(f, f_pre, links, force_frame="wall")
        f = bfl_bounce_back_sparse(f, f_pre, links)
        del f_pre
        if step % 50 == 0:
            hist.append(
                {
                    "step": step,
                    "cd_wet": float(fwet[0]) / dpS,
                    "cd_lab": float(flab[0].item()) / dpS,
                    "cd_wall": float(fwall[0].item()) / dpS,
                }
            )
        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)

    out = {
        "D": D,
        "Re": Re,
        "steps": steps,
        "cd_ref": cd_ref(Re),
        "hist": hist,
        "sim_time_s": time.time() - t0,
    }
    Path("runs").mkdir(parents=True, exist_ok=True)
    with open("runs/probe_re400_wall_frame.json", "w") as fh:
        json.dump(out, fh, indent=2)
    for e in hist:
        print(
            f"step {e['step']}: wet={e['cd_wet']:.4f} lab={e['cd_lab']:.4f} wall={e['cd_wall']:.4f}"
        )


if __name__ == "__main__":
    main()
