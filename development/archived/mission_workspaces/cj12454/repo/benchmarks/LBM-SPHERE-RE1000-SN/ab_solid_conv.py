"""A/B test: solid-mask convention for the BFL sphere chain (mission 30420).

Compares the repo-verified BFL convention (solid = r2 < R**2, as used by
sphere_drag_bfl.sphere_links and compute_q_sphere) against the wet-node
convention (solid = r2 <= (R-0.5)**2) used by the R1 run.py, on the same
Re=1000 sphere at short time.  Same chain, same seed, same everything else.
"""

import functools
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from tensorlbm.bfl_common import (
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import bounce_back_cells_3d, far_field_bc_3d
from tensorlbm.interpolated_bc import compute_q_sphere
from tensorlbm.solver3d import (
    collide_mrt3d_low_memory,
    correct_mass3d,
    equilibrium3d_low_memory,
    stream3d_roll,
)


def run(D, steps, lat, up, down, ulb, conv, seed=0):
    torch.manual_seed(seed)
    nz = int(round((up + down) * D))
    ny = int(round(2 * lat * D))
    nx = int(round(2 * lat * D))
    Re = 1000.0
    tau = 0.5 + 3.0 * ulb * D / Re
    nu_lb = (tau - 0.5) / 3.0
    R = 0.5 * D
    dpS = 0.5 * ulb**2 * math.pi * R**2
    cx = up * D
    cy = lat * D
    cz = lat * D
    zz, yy, xx = torch.meshgrid(torch.arange(nz), torch.arange(ny), torch.arange(nx), indexing="ij")
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2
    if conv == "R":
        solid = r2 < R * R  # repo BFL convention (cells with centre inside sphere)
    elif conv == "R_le":
        solid = r2 <= R * R
    elif conv == "R_half":
        solid = r2 <= (R - 0.5) ** 2  # wet-node / half-way (R1 run.py)
    else:
        raise ValueError(conv)
    n_solid = int(solid.sum().item())
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, torch.device("cpu"))
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    rho = torch.full((nz, ny, nx), 1.0)
    ux = torch.full((nz, ny, nx), ulb)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    f = equilibrium3d_low_memory(rho, ux, uy, uz)
    bc = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    ff = functools.partial(far_field_bc_3d, bc_config=bc)
    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    target_mass = float(f.sum().item())
    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        fsp = f.reshape(19, -1)[:, solid_idx]
        f = collide_mrt3d_low_memory(f, tau=0.5036)
        f.reshape(19, -1)[:, solid_idx] = fsp
        f = bounce_back_cells_3d(f, solid)
        fpre = f.clone()
        f = stream3d_roll(f)
        f = ff(f, ulb)
        force3, _ = bfl_force_ledger_sparse(f, fpre, links)
        f = bfl_bounce_back_sparse(f, fpre, links)
        if step % 25 == 0:
            cd = float(force3[0].item()) / dpS
            hist.append({"step": step, "cd": cd})
        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        if step % 500 == 0 and not bool(torch.isfinite(f).all()):
            return {"conv": conv, "diverged": True, "step": step, "hist": hist, "n_solid": n_solid}
    return {
        "conv": conv,
        "diverged": False,
        "step": steps,
        "hist": hist,
        "n_solid": n_solid,
        "wall_s": time.time() - t0,
    }


if __name__ == "__main__":
    D, steps = 16, 100
    out = {}
    for conv in ["R", "R_le", "R_half"]:
        r = run(D, steps, 3, 3, 5, 0.05, conv)
        cd = sum(h["cd"] for h in r["hist"][-20:]) / len(r["hist"][-20:])
        out[conv] = {
            "cd_tail20": cd,
            "n_solid": r["n_solid"],
            "diverged": r["diverged"],
            "wall_s": r.get("wall_s"),
        }
        print(f"{conv}: n_solid={r['n_solid']}  cd_tail20={cd:.4f}  diverged={r['diverged']}")
    print(json.dumps(out, indent=2))
