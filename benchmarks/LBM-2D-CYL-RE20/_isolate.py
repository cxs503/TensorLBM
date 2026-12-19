#!/usr/bin/env python3
"""Isolate the LBM-2D-CYL-RE20 drag bug: compare BFL(wrong f_pre) / BFL(correct) / standard BB.

Small domain (D=20, 25D x 12D), short run (3000 steps), BGK, Re=20.
"""

from __future__ import annotations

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

    rho0 = torch.ones((ny, nx), device=device)
    f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
    f_rest = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))
    f = torch.where(solid.unsqueeze(0), f_rest, f)

    fx_h = []
    t0 = time.time()
    for step in range(1, steps + 1):
        if arm == "bfl_wrong":
            # BUG: f_pre taken BEFORE collision (pre-collision, not post-collision)
            f_pre = f.clone()
            f = collide_bgk(f, tau)
            f = stream(f)
            lx, ly = compute_obstacle_forces(f, solid)
            f = interpolated_bounce_back(f, f_pre, sdf, solid, C.to(device), OPPOSITE.to(device))
        elif arm == "bfl_correct":
            # FIX: f_pre = post-collision (after collide, before stream)
            f = collide_bgk(f, tau)
            f_pre = f.clone()
            f = stream(f)
            lx, ly = compute_obstacle_forces(f, solid)
            f = interpolated_bounce_back(f, f_pre, sdf, solid, C.to(device), OPPOSITE.to(device))
        elif arm == "bb":
            # Standard half-way bounce-back (LBM-CYL-DRAG-RE100 style)
            f = collide_bgk(f, tau)
            f = stream(f)
            lx, ly = compute_obstacle_forces(f, solid)
            f = bounce_back_cells(f, solid)
        else:
            raise ValueError(arm)

        # Inlet / outlet / slip (same for all arms)
        f = zou_he_inlet_velocity(f, u_in)
        f = zou_he_outlet_pressure(f, rho_out=1.0)
        f[:, 0, :] = f[:, 1, :]
        f[:, -1, :] = f[:, -2, :]
        fx_h.append(float(lx.item()))
        if step % 500 == 0:
            print(f"[{arm}] step {step}/{steps} fx={lx.item():.4f}", flush=True)
        if step % 1000 == 0 and not bool(torch.isfinite(f).all().item()):
            raise RuntimeError(f"non-finite at step {step} ({arm})")

    q_dyn = 0.5 * u_in * u_in * D
    cd = np.asarray(fx_h, dtype=np.float64) / q_dyn
    w0 = max(0, steps - 500)
    cd_mean = float(cd[w0:].mean())
    cd_std = float(cd[w0:].std())
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"series_{arm}.npz", cd=cd)
    print(
        f"[{arm}] D={D} steps={steps} Cd={cd_mean:.4f} ± {cd_std:.4f} (elapsed {time.time() - t0:.1f}s)"
    )
    return {"arm": arm, "D": D, "steps": steps, "cd_mean": cd_mean, "cd_std": cd_std}


if __name__ == "__main__":
    out = Path("/tmp/cyl_isolate")
    results = {}
    for arm in ["bfl_wrong", "bfl_correct", "bb"]:
        results[arm] = run_arm(10, 500, arm, out)
    with open(out / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))
