#!/usr/bin/env python3
"""LBM-2D-CYL-RE20 — steady flow past a 2D circular cylinder at Re=20.

Physics
-------
Two-dimensional incompressible flow past a circular cylinder at Re = 20
(steady, attached flow, below the vortex-shedding onset at Re~47).
The measured quantity is the time-averaged drag coefficient ``Cd``.

Reference
---------
Norberg, C. (1993). "Flow around rectangular cylinders: pressure forces and
wake frequencies". J. Wind Eng. Ind. Aerodyn. 49:187-196.  Re = 20 data
point for a circular cylinder: ``Cd = 2.05``.

Implementation (library primitives only)
----------------------------------------
``collide_bgk`` / ``stream``  ->  ``compute_obstacle_forces`` (Ladd MEM on the
cylinder *surface* cells) -> ``bounce_back_cells`` (half-way no-slip on the
cylinder) -> ``zou_he_inlet_velocity`` + ``zou_he_outlet_pressure`` + slip
walls.

Why surface-only MEM + frozen solid (R2 fix)
--------------------------------------------
Round 1 (m33274) used ``interpolated_bounce_back`` (BFL) with the *pre-collision*
population as ``f_pre`` and the Ladd sum over **all** solid cells.  Two defects
were identified and fixed here:

1. **``f_pre`` time level.**  The BFL operator
   (:func:`tensorlbm.boundary.interpolated_bounce_back.interpolated_bounce_back`)
   documents ``f_pre`` as the *post-collision* (pre-streaming) population at
   time ``n``; the R1 runner captured it *before* ``collide_bgk``, i.e. the
   previous step's pre-collision state.  That puts the interpolation one
   relaxation step out of phase and is a first-order error on every cut link.

2. **Interior solid->solid links in the Ladd sum.**  The R1 force used
   :func:`tensorlbm.boundaries.compute_obstacle_forces` over the *full* solid
   mask.  That helper sums ``2 c_i f_i`` over **all** directions at **all**
   solid nodes; on a curved staircase body the solid->solid ("interior")
   links do **not** cancel pairwise (the populations at interior solid nodes
   are not mirrored when only the cut links are bounced), so the sum picks up
   a spurious O(1) background.  The repo's own momentum-exchange module
   (:mod:`tensorlbm.momentum_exchange`) documents this: the two estimators
   differ by ~30 % on the 2-D cylinder of ``benchmarks/LBM-CYL-DRAG-RE100``.

   The fix follows the *verified* Schäfer-Turek 2D-1 runner
   (:mod:`tensorlbm.cylinder_st2d1`, ``benchmarks/verified/cylinder/re20_st``):
   (a) the solid cells are **frozen** (they keep their pre-collision
   populations, ``f = where(solid, before, collided)``), so the interior
   solid->solid links carry no evolving momentum; and (b) the Ladd sum is
   evaluated on the **surface** cells only (``surface = solid & (fluid
   neighbour in any of the 4 cardinal directions)``), which is the set of
   cells that actually exchange momentum with the fluid.  This is the
   configuration the verified runner uses for the same Re=20 cylinder
   (confined variant, Cd=5.58 vs the official 5.5795).

Usage
-----
    PYTHONPATH=src python3 benchmarks/LBM-2D-CYL-RE20/run.py \
        --D 40 --steps 15000 --out runs/cyl_re20_D40
    PYTHONPATH=src python3 benchmarks/LBM-2D-CYL-RE20/run.py \
        --D 60 --steps 30000 --out runs/cyl_re20_D60
"""

from __future__ import annotations

import argparse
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
from tensorlbm.d2q9 import equilibrium
from tensorlbm.solver import collide_bgk, stream

CKPT_NAME = "checkpoint.npz"


def cylinder_mask(
    nx: int, ny: int, cx: float, cy: float, radius: float, device: torch.device
) -> torch.Tensor:
    """Boolean mask of a circular obstacle (cell centres strictly inside the radius)."""
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=device, dtype=torch.float32),
        torch.arange(nx, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return (xx - cx) ** 2 + (yy - cy) ** 2 < (radius - 0.01) ** 2


def cylinder_surface(solid: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Surface cells = solid cells with a fluid neighbour in any cardinal direction.

    This is the set of cells that exchange momentum with the fluid (the
    ``surface`` mask of the verified ``tensorlbm.cylinder_st2d1`` runner).
    """
    fluid = ~solid
    return solid & (
        torch.roll(fluid, 1, 0)
        | torch.roll(fluid, -1, 0)
        | torch.roll(fluid, 1, 1)
        | torch.roll(fluid, -1, 1)
    )


def run(
    D: int,
    steps: int,
    out_dir: Path,
    snapshot: bool = True,
    checkpoint_every: int = 2000,
    resume: bool = False,
):
    Re = 20.0
    u_in = 0.05  # lattice velocity
    nu = u_in * D / Re
    tau = 0.5 + 3.0 * nu

    device = torch.device("cpu")
    nx, ny = int(25 * D), int(12 * D)
    x_cyl, y_cyl = 5.0 * D, ny / 2.0
    radius = D / 2.0

    solid = cylinder_mask(nx, ny, x_cyl, y_cyl, radius, device)
    surface = cylinder_surface(solid, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    fx_h: list[float] = []
    ckpt_path = out_dir / CKPT_NAME
    if resume and ckpt_path.exists():
        ck = np.load(ckpt_path)
        f = torch.from_numpy(ck["f"].astype(np.float32))
        start_step = int(ck["step"])
        fx_h = [float(v) for v in ck["fx"]]
        print(f"[resume] from step {start_step} ({len(fx_h)} force samples)", flush=True)
    else:
        rho0 = torch.ones((ny, nx), device=device)
        f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
        # Body cells start at rest equilibrium to avoid a starting impulse
        f_rest = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))
        f = torch.where(solid.unsqueeze(0), f_rest, f)

    t0 = time.time()
    for step in range(start_step + 1, steps + 1):
        # Frozen-solid step (verified st2d1 convention): the solid cells keep
        # their pre-collision populations, so the interior solid->solid links
        # carry no evolving momentum and the surface-only Ladd sum is exact.
        before = f
        collided = collide_bgk(f, tau)
        f = torch.where(solid.unsqueeze(0), before, collided)
        f = stream(f)

        # Ladd momentum exchange on the *surface* cells (post-stream,
        # pre-bounce-back) — the set of cells that actually hand momentum
        # to the body.
        lx, ly = compute_obstacle_forces(f, surface)

        # Half-way no-slip on the cylinder (all solid cells)
        f = bounce_back_cells(f, solid)

        # Inlet (Zou/He velocity)
        f = zou_he_inlet_velocity(f, u_in)
        # Outlet (Zou/He pressure, rho=1)
        f = zou_he_outlet_pressure(f, rho_out=1.0)
        # Top/Bottom slip walls (zero-gradient)
        f[:, 0, :] = f[:, 1, :]
        f[:, -1, :] = f[:, -2, :]

        fx_h.append(float(lx.item()))

        if 0 < checkpoint_every and step % checkpoint_every == 0 and step <= steps:
            np.savez_compressed(
                ckpt_path,
                f=f.cpu().numpy(),
                step=step,
                fx=np.asarray(fx_h, dtype=np.float64),
            )
        if step % 2000 == 0:
            rate = (start_step + step) / max(time.time() - t0, 1e-9)
            eta = (steps - step) / max(rate, 1e-9)
            print(f"[step {step}/{steps}] {rate:.1f} steps/s, ETA {eta / 60:.1f} min", flush=True)
        if step % 1000 == 0 and not bool(torch.isfinite(f).all().item()):
            raise RuntimeError(f"non-finite populations at step {step} (D={D})")
    elapsed = time.time() - t0
    if not bool(torch.isfinite(f).all().item()):
        raise RuntimeError(f"D={D}: non-finite populations after {steps} steps")

    q_dyn = 0.5 * u_in * u_in * D  # rho = 1, D in lattice units
    cd = np.asarray(fx_h, dtype=np.float64) / q_dyn

    # Steady-state window: last 2000 steps
    w0 = max(0, steps - 2000)
    cd_mean = float(cd[w0:].mean())
    cd_std = float(cd[w0:].std())

    # Reference comparison
    ref_cd = 2.05
    rel_tol = 0.08
    err_cd = abs(cd_mean - ref_cd) / ref_cd
    passed = err_cd <= rel_tol

    result = {
        "D": D,
        "steps": steps,
        "cd_mean": cd_mean,
        "cd_std": cd_std,
        "ref_cd": ref_cd,
        "rel_error": err_cd,
        "tolerance": rel_tol,
        "passed": passed,
        "elapsed_s": elapsed,
        "n_solid_cells": int(solid.sum().item()),
        "n_surface_cells": int(surface.sum().item()),
    }

    # Save results
    with open(out_dir / "results.json", "w") as f:
        json.dump(result, f, indent=2)

    # Save series for plotting
    np.savez_compressed(out_dir / "series.npz", cd=cd)

    print(
        f"[D={D}] Cd = {cd_mean:.4f} ± {cd_std:.4f} (ref={ref_cd}, err={err_cd:.2%}, {'PASS' if passed else 'FAIL'})",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="LBM-2D-CYL-RE20 benchmark runner")
    parser.add_argument("--D", type=int, default=40, help="Cylinder diameter in lattice units")
    parser.add_argument("--steps", type=int, default=15000, help="Number of time steps")
    parser.add_argument("--out", type=str, default="runs/cyl_re20_D40", help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    args = parser.parse_args()

    out_dir = Path(args.out)
    run(D=args.D, steps=args.steps, out_dir=out_dir, resume=args.resume)


if __name__ == "__main__":
    main()
