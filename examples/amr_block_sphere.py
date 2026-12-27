"""Sphere drag at Re = 100: uniform coarse, uniform fine and shell-refined block.

Three cases share the same physical domain (a periodic channel in ``y``/``z``
with an equilibrium inlet and a zero-gradient outlet in ``x``):

``coarse``  uniform grid, sphere diameter ``D`` coarse cells;
``fine``    uniform grid, sphere diameter ``2 D`` cells (the reference);
``amr``     coarse grid of diameter ``D`` with one refined block (ratio 2)
            around the sphere, i.e. the sphere surface is resolved like the
            fine case while the far field stays coarse.

The drag is measured with the momentum-exchange method on the level that owns
the solid.  Results are written as JSON so that the numbers in the report are
never transcribed by hand.

Usage::

    python examples/amr_block_sphere.py --case amr --diameter 32 --steps 3000 \
        --out runs/sphere_amr.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from tensorlbm.amr_block import (
    BlockAMR,
    BlockAMRConfig,
    Box,
    collide_bgk,
    convective_tau,
    d3q19_equilibrium,
    momentum_exchange_force,
    stream_pull,
)


def sphere_solid(shape, centre, radius, device) -> torch.Tensor:
    nz, ny, nx = shape
    z = torch.arange(nz, device=device, dtype=torch.float32) + 0.5
    y = torch.arange(ny, device=device, dtype=torch.float32) + 0.5
    x = torch.arange(nx, device=device, dtype=torch.float32) + 0.5
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    dist2 = (zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2
    return dist2 < radius * radius


def inlet_outlet(u_in: float, device, dtype):
    """Equilibrium inlet at x = 0 and zero-gradient outlet at x = -1."""

    def hook(f: torch.Tensor) -> torch.Tensor:
        rho = torch.ones((f.shape[1], f.shape[2]), dtype=dtype, device=device)
        u = torch.zeros((3, f.shape[1], f.shape[2]), dtype=dtype, device=device)
        u[0] = u_in
        f[:, :, :, 0] = d3q19_equilibrium(rho, u * rho)
        f[:, :, :, -1] = f[:, :, :, -2]
        return f

    return hook


def run_uniform(
    case: str,
    diameter: int,
    steps: int,
    u_in: float,
    reynolds: float,
    device,
    dtype,
    nx_factor: int = 4,
    start_step: int = 0,
    end_step: int | None = None,
    resume: Path | None = None,
    checkpoint: Path | None = None,
):
    """Uniform-grid reference run (coarse or fine).

    ``start_step``/``end_step`` bound the chunk this process executes;
    ``steps`` is the total run length and fixes the averaging window.
    ``resume`` loads the populations at ``start_step``; ``checkpoint``
    stores them at ``end_step`` so a long run can be split across jobs.
    """
    ratio = 2 if case == "fine" else 1
    d = diameter * ratio
    nz, ny, nx = 2 * d, 2 * d, nx_factor * d
    nu = u_in * d / reynolds
    tau = 0.5 + 3.0 * nu
    shape = (nz, ny, nx)
    solid = sphere_solid(shape, (nz / 2.0, ny / 2.0, 1.5 * d), d / 2.0, device)
    if resume is not None:
        state = torch.load(resume, map_location=device)
        f = state["f"]
    else:
        rho = torch.ones(shape, dtype=dtype, device=device)
        u = torch.zeros((3, *shape), dtype=dtype, device=device)
        u[0] = u_in
        u[:, solid] = 0.0
        f = d3q19_equilibrium(rho, u * rho)
    hook = inlet_outlet(u_in, device, dtype)
    area = math.pi * d * d / 4.0
    end = steps if end_step is None else end_step
    samples = []
    t0 = time.time()
    for step in range(start_step + 1, end + 1):
        post = collide_bgk(f, tau, frozen=solid)
        force = momentum_exchange_force(post, solid)
        f = hook(stream_pull(post, periodic=(False, True, True), solid=solid))
        if step > steps // 2:
            samples.append(float(force[0]))
        if step % max(1, steps // 10) == 0:
            cd_now = float(force[0]) / (0.5 * 1.0 * u_in * u_in * area)
            print(
                f"  [{case}] step {step}/{steps} Cd={cd_now:.4f} t={time.time() - t0:.1f}s",
                flush=True,
            )
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"step": end, "f": f}, checkpoint)
    cd = sum(samples) / max(len(samples), 1) / (0.5 * 1.0 * u_in * u_in * area) if samples else None
    return {
        "case": case,
        "cells": nz * ny * nx,
        "steps": steps,
        "chunk": [start_step + 1, end],
        "cell_updates": nz * ny * nx * (end - start_step),
        "tau": tau,
        "nu": nu,
        "diameter_cells": d,
        "cd": cd,
        "cd_samples": len(samples),
        "wall_seconds": time.time() - t0,
        "min_population": float(f[:, ~solid].min()),
    }


def run_amr(
    diameter: int,
    steps: int,
    u_in: float,
    reynolds: float,
    pad: int,
    device,
    dtype,
    nx_factor: int = 4,
    start_step: int = 0,
    end_step: int | None = None,
    resume: Path | None = None,
    checkpoint: Path | None = None,
):
    """Coarse grid with one refined block around the sphere.

    ``start_step``/``end_step`` bound the chunk this process executes;
    ``steps`` is the total run length and fixes the averaging window.
    ``resume`` loads the coarse and fine populations at ``start_step``;
    ``checkpoint`` stores them at ``end_step``.
    """
    d = diameter
    nz, ny, nx = 2 * d, 2 * d, nx_factor * d
    nu = u_in * d / reynolds
    tau_c = 0.5 + 3.0 * nu
    tau_f = convective_tau(tau_c)
    centre = (nz / 2.0, ny / 2.0, 1.5 * d)
    shape = (nz, ny, nx)
    coarse_solid = sphere_solid(shape, centre, d / 2.0, device)
    half = d // 2 + pad
    cz, cy, cx = (int(round(v)) for v in centre)
    box = Box(cz - half, cz + half, cy - half, cy + half, cx - half, cx + half)
    bz, by, bx = box.shape
    fine_shape = (2 * bz + 2, 2 * by + 2, 2 * bx + 2)
    fine_centre = (
        2 * (centre[0] - box.z0) + 1,
        2 * (centre[1] - box.y0) + 1,
        2 * (centre[2] - box.x0) + 1,
    )
    fine_solid = sphere_solid(fine_shape, fine_centre, float(d), device)
    fine_solid[0] = False
    fine_solid[-1] = False
    fine_solid[:, 0] = False
    fine_solid[:, -1] = False
    fine_solid[:, :, 0] = False
    fine_solid[:, :, -1] = False

    rho = torch.ones(shape, dtype=dtype, device=device)
    u = torch.zeros((3, *shape), dtype=dtype, device=device)
    u[0] = u_in
    u[:, coarse_solid] = 0.0
    coarse_f = d3q19_equilibrium(rho, u * rho)
    config = BlockAMRConfig(
        box=box,
        tau_coarse=tau_c,
        periodic=(True, True, False),
        coarse_stream_hook=inlet_outlet(u_in, device, dtype),
        conservation="target_bookkeeping",
        diagnostics_every=50,
    )
    amr = BlockAMR(coarse_f, config)
    amr.fine_solid = fine_solid
    # the coarse solid lies inside the block, so the coarse level has none
    amr.coarse_solid = None
    inner = torch.zeros((19, 2 * bz, 2 * by, 2 * bx), dtype=dtype, device=device)
    zf = box.z0 + (torch.arange(2 * bz, device=device, dtype=torch.float32) + 0.5) * 0.5
    yf = box.y0 + (torch.arange(2 * by, device=device, dtype=torch.float32) + 0.5) * 0.5
    xf = box.x0 + (torch.arange(2 * bx, device=device, dtype=torch.float32) + 0.5) * 0.5
    zz, yy, xx = torch.meshgrid(zf, yf, xf, indexing="ij")
    uf = torch.zeros((3, 2 * bz, 2 * by, 2 * bx), dtype=dtype, device=device)
    uf[0] = u_in
    solid_inner = fine_solid[1:-1, 1:-1, 1:-1]
    uf[:, solid_inner] = 0.0
    rhof = torch.ones((2 * bz, 2 * by, 2 * bx), dtype=dtype, device=device)
    inner = d3q19_equilibrium(rhof, uf * rhof)
    amr.set_fine_state(inner)

    if resume is not None:
        state = torch.load(resume, map_location=device)
        amr.coarse = state["coarse"]
        amr.fine = state["fine"]
    d_fine = 2 * d
    area = math.pi * d_fine * d_fine / 4.0
    end = steps if end_step is None else end_step
    samples = []
    t0 = time.time()
    for step in range(start_step + 1, end + 1):
        amr.step()
        force = amr.fine_momentum_exchange()
        if step > steps // 2:
            samples.append(float(force[0]))
        if step % max(1, steps // 10) == 0:
            cd_now = float(force[0]) / (0.5 * 1.0 * u_in * u_in * area)
            print(
                f"  [amr] step {step}/{steps} Cd={cd_now:.4f} t={time.time() - t0:.1f}s", flush=True
            )
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"step": end, "coarse": amr.coarse, "fine": amr.fine}, checkpoint)
    cd = sum(samples) / max(len(samples), 1) / (0.5 * 1.0 * u_in * u_in * area) if samples else None
    cells = nz * ny * nx + 8 * bz * by * bx
    return {
        "case": "amr",
        "coarse_cells": nz * ny * nx,
        "fine_cells": 8 * bz * by * bx,
        "cells": cells,
        "steps": steps,
        "cell_updates": cells * steps,
        "tau_coarse": tau_c,
        "tau_fine": tau_f,
        "nu_coarse": nu,
        "diameter_coarse_cells": d,
        "diameter_fine_cells": d_fine,
        "box": [box.z0, box.z1, box.y0, box.y1, box.x0, box.x1],
        "chunk": [start_step + 1, end],
        "cd": cd,
        "cd_samples": len(samples),
        "wall_seconds": time.time() - t0,
        "min_population": amr.ledger.min_population,
        "diagnostics": amr.diagnostics(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("coarse", "fine", "amr"), required=True)
    parser.add_argument("--diameter", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--u-in", type=float, default=0.1)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--pad", type=int, default=4)
    parser.add_argument("--nx-factor", type=int, default=4)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--end-step", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    print(
        f"case={args.case} D={args.diameter} steps={args.steps} threads={args.threads}", flush=True
    )
    if args.case == "amr":
        result = run_amr(
            args.diameter,
            args.steps,
            args.u_in,
            args.reynolds,
            args.pad,
            device,
            dtype,
            args.nx_factor,
            args.start_step,
            args.end_step,
            args.resume,
            args.checkpoint,
        )
    else:
        result = run_uniform(
            args.case,
            args.diameter,
            args.steps,
            args.u_in,
            args.reynolds,
            device,
            dtype,
            args.nx_factor,
            args.start_step,
            args.end_step,
            args.resume,
            args.checkpoint,
        )
    result["threads"] = args.threads
    result["dtype"] = args.dtype
    print(json.dumps(result, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
