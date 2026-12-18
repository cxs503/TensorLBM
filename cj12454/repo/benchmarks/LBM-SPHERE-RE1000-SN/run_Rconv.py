"""R2 variant: LBM-SPHERE-RE1000-SN with the repo-verified BFL solid-mask
convention (solid = r2 < R**2, as used by sphere_drag_bfl.sphere_links and
compute_q_sphere) instead of the R1 wet-node convention (r2 <= (R-0.5)**2).

Same chain, same seed, same everything else — only the solid-mask line
differs.  Used to test whether the R1 mask inconsistency (cells in the
shell (R-0.5, R] treated as fluid by NoDynamics/bounce-back but as solid
by the BFL link precompute) changes the long-time drag at Re=1000.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import argparse
import functools
import json
import math
import time

import torch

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


def run_case(out_path, D, steps, lat, up, down, tau, ulb, sample, seed=0):
    torch.manual_seed(seed)
    nz = int(round((up + down) * D))
    ny = int(round(2 * lat * D))
    nx = int(round(2 * lat * D))
    nu_lb = (tau - 0.5) / 3.0
    re_eff = ulb * D / nu_lb
    R = 0.5 * D
    dpS = 0.5 * ulb**2 * math.pi * R**2
    cx = up * D
    cy = lat * D
    cz = lat * D
    zz, yy, xx = torch.meshgrid(torch.arange(nz), torch.arange(ny), torch.arange(nx), indexing="ij")
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2
    solid = r2 < R * R  # repo-verified BFL convention (cells with centre inside sphere)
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
        f = collide_mrt3d_low_memory(f, tau=tau)
        f.reshape(19, -1)[:, solid_idx] = fsp
        f = bounce_back_cells_3d(f, solid)
        fpre = f.clone()
        f = stream3d_roll(f)
        f = ff(f, ulb)
        force3, _ = bfl_force_ledger_sparse(f, fpre, links)
        f = bfl_bounce_back_sparse(f, fpre, links)
        if step % sample == 0:
            cd = float(force3[0].item()) / dpS
            hist.append({"step": step, "cd": cd})
        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        if step % 500 == 0 and not bool(torch.isfinite(f).all()):
            break
    n_win = max(1, len(hist) // 5)
    win = hist[-n_win:] if hist else []
    cd_mean = sum(h["cd"] for h in win) / len(win) if win else float("nan")
    cd_ref = 24.0 / re_eff * (1.0 + 0.15 * re_eff**0.687)
    rel_err = (cd_mean - cd_ref) / cd_ref if cd_ref else float("nan")
    meta = {
        "case": "LBM-SPHERE-RE1000-SN",
        "solid_conv": "R",
        "D": D,
        "steps": steps,
        "domain_lu": [nz, ny, nx],
        "tau": tau,
        "u_lb": ulb,
        "re_eff": re_eff,
        "cd_mean": cd_mean,
        "cd_ref": cd_ref,
        "rel_err_pct": rel_err * 100.0,
        "n_solid": n_solid,
        "n_window": n_win,
        "wall_s": time.time() - t0,
        "diverged": not bool(torch.isfinite(f).all()) if hist else False,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"meta": meta, "history": hist}, fh, indent=2)
    print(f"Cd_mean={cd_mean:.6f} ref={cd_ref:.6f} rel_err={rel_err * 100:+.3f}% n_solid={n_solid}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--D", type=int, default=24)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lat", type=float, default=3.0)
    ap.add_argument("--up", type=float, default=3.0)
    ap.add_argument("--down", type=float, default=5.0)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--ulb", type=float, default=0.05)
    ap.add_argument("--sample", type=int, default=25)
    args = ap.parse_args()
    if args.tau is None:
        args.tau = 0.5 + 3.0 * args.ulb * args.D / 1000.0
    run_case(
        args.out, args.D, args.steps, args.lat, args.up, args.down, args.tau, args.ulb, args.sample
    )
