#!/usr/bin/env python3
"""Focused test: surface-only force + no-collide-solid vs standard."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from tensorlbm.boundaries import (
    bounce_back_cells,
    compute_obstacle_forces,
    zou_he_inlet_velocity,
    zou_he_outlet_pressure,
)
from tensorlbm.boundary.interpolated_bounce_back import interpolated_bounce_back
from tensorlbm.d2q9 import OPPOSITE, C, equilibrium
from tensorlbm.momentum_exchange import (
    fluid_solid_link_index_2d,
    momentum_exchange_pair_2d,
    momentum_exchange_wet_node_2d,
)
from tensorlbm.solver import collide_bgk, stream


def cylinder_mask(nx, ny, cx, cy, radius, device):
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=device, dtype=torch.float32),
        torch.arange(nx, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return (xx - cx) ** 2 + (yy - cy) ** 2 < (radius - 0.01) ** 2


def cylinder_sdf(nx, ny, cx, cy, radius, device):
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=device, dtype=torch.float32),
        torch.arange(nx, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - (radius - 0.01)


def surface_mask(solid, device):
    """Solid cells with at least one fluid neighbor (boundary cells)."""
    fluid = ~solid
    surf = solid.clone()
    for i in range(1, 9):
        shift = tuple(int(v) for v in reversed(C[i].tolist()))
        nb_fluid = torch.roll(fluid, tuple(-v for v in shift), dims=(0, 1))
        surf = surf | (solid & nb_fluid)
    return surf


def run_arm(D, steps, arm, out_dir):
    Re = 20.0
    u_in = 0.05
    nu = u_in * D / Re
    tau = 0.5 + 3.0 * nu
    device = torch.device("cpu")
    nx, ny = int(25 * D), int(12 * D)
    x_cyl, y_cyl = 5.0 * D, ny / 2.0
    radius = D / 2.0
    solid = cylinder_mask(nx, ny, x_cyl, y_cyl, radius, device)
    sdf = cylinder_sdf(nx, ny, x_cyl, y_cyl, radius, device)
    surf = surface_mask(solid, device)
    link_index = fluid_solid_link_index_2d(solid)
    rho0 = torch.ones((ny, nx), device=device)
    f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
    f_rest = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))
    f = torch.where(solid.unsqueeze(0), f_rest, f)
    fx_h = []
    t0 = time.time()
    for step in range(1, steps + 1):
        if "nocol" in arm:
            # solid cells do NOT collide (keep pre-collision values)
            before = f
            collided = collide_bgk(f, tau)
            f = torch.where(solid.unsqueeze(0), before, collided)
            f_pre = f.clone()
            f = stream(f)
        else:
            f = collide_bgk(f, tau)
            f_pre = f.clone()
            f = stream(f)
        # force
        if "wet" in arm:
            lx, ly = momentum_exchange_wet_node_2d(f, solid, link_index=link_index)
        elif "pair" in arm:
            lx, ly = momentum_exchange_pair_2d(f, solid, link_index=link_index)
        elif "surf" in arm:
            lx, ly = compute_obstacle_forces(f, surf)
        else:
            lx, ly = compute_obstacle_forces(f, solid)
        # boundary
        if "bfl" in arm:
            f = interpolated_bounce_back(f, f_pre, sdf, solid, C.to(device), OPPOSITE.to(device))
        else:
            f = bounce_back_cells(f, solid)
        f = zou_he_inlet_velocity(f, u_in)
        f = zou_he_outlet_pressure(f, rho_out=1.0)
        f[:, 0, :] = f[:, 1, :]
        f[:, -1, :] = f[:, -2, :]
        fx_h.append(float(lx))
        if step % 300 == 0:
            print(f"[{arm}] step {step}/{steps} fx={lx:.4f}", flush=True)
        if step % 500 == 0 and not bool(torch.isfinite(f).all().item()):
            raise RuntimeError(f"non-finite at {step} ({arm})")
    q_dyn = 0.5 * u_in * u_in * D
    cd = np.asarray(fx_h, dtype=np.float64) / q_dyn
    w0 = max(0, steps - 300)
    cd_mean = float(cd[w0:].mean())
    cd_std = float(cd[w0:].std())
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"series_{arm}.npz", cd=cd)
    print(
        f"[{arm}] D={D} steps={steps} Cd={cd_mean:.4f} ± {cd_std:.4f} (elapsed {time.time() - t0:.1f}s)"
    )
    return {"arm": arm, "D": D, "steps": steps, "cd_mean": cd_mean, "cd_std": cd_std}


if __name__ == "__main__":
    out = Path("runs/cyl_focus_test")
    results = {}
    for arm in ["bb_surf", "bb_wet", "bb_pair", "nocol_bb_surf", "nocol_bb_wet", "bfl_wet"]:
        results[arm] = run_arm(10, 400, arm, out)
    with open(out / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))
