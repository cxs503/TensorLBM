#!/usr/bin/env python3
"""Soft-vs-hard wall-treatment drag comparison (self-contained, CPU-runnable).

This example isolates the *wall treatment* as the only variable and measures
the resulting drag coefficient on a single 3D obstacle in a channel:

* **hard arm**  -- classical half-way bounce-back (full no-slip) on the
  obstacle surface.
* **soft arm**  -- soft bounce-back: at every obstacle-surface cell the
  post-collision population is replaced by the convex mix
  ``w * f + (1 - w) * f_opp`` with a fluid weight ``0 < w < 1``.  ``w = 0``
  reproduces the hard arm exactly, so the two arms share one code path and
  the only difference is the weight.

Both arms use the *same* voxelized (staircase) obstacle, the same grid, the
same inlet/outlet/side-wall boundary conditions, the same collision operator
(BGK) and the same deterministic initial field.  The drag is measured with
the standard momentum-exchange formula and normalised to a drag coefficient

    C_D = F_x / (0.5 * rho0 * u_in^2 * A_proj),   A_proj = pi * R^2.

The deliverable is the ratio ``C_D_soft / C_D_hard`` and its direction.  The
full-scale SUBOFF reference (L=60, Re=1000: C_D 0.1442 soft vs 0.0741 hard,
ratio 1.94x) requires the production wall-model runner at L=60; this example
reproduces the *method* at a container-feasible scale so the comparison is
rerunnable and the direction/magnitude of the wall-treatment effect is
measured, not assumed.

Usage (container micro-scale):
    PYTHONPATH=$PWD/src python3 examples/theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py \
        --nx 40 --ny 28 --nz 28 --radius 4 --u-in 0.05 --re 100 \
        --warm 150 --steps 250 --soft-w 0.5 --out /tmp/wall_sh.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from tensorlbm.boundary.boundaries3d import (
    bounce_back_cells_3d,
    free_slip_cells_3d,
    make_channel_wall_mask_3d,
    sphere_mask,
)
from tensorlbm.d3q19 import C, OPPOSITE, equilibrium3d
from tensorlbm.solver3d import collide_bgk3d, stream3d


def _equilibrium_inlet(
    f: torch.Tensor, u_in: float, rho0: float, c: torch.Tensor
) -> torch.Tensor:
    """Equilibrium velocity inlet on the x=0 face (D3Q19).

    Unknown populations (lattice velocity c_x < 0, i.e. arriving from outside
    the domain) are reset to the equilibrium at (rho0, u_in, 0, 0).  This is
    the same inlet convention as the production SUBOFF fast path.
    """
    out = f.clone()
    feq = equilibrium3d(
        torch.full(f.shape[1:], rho0, device=f.device, dtype=f.dtype),
        torch.full(f.shape[1:], u_in, device=f.device, dtype=f.dtype),
        torch.zeros(f.shape[1:], device=f.device, dtype=f.dtype),
        torch.zeros(f.shape[1:], device=f.device, dtype=f.dtype),
        device=f.device,
    )
    cx = c[:, 0]
    for k in range(f.shape[0]):
        if cx[k].item() < 0:
            out[k, 0] = feq[k, 0]
    return out


def _copy_outlet(f: torch.Tensor) -> torch.Tensor:
    """Copy (zero-gradient) outlet on the x=nx-1 face."""
    out = f.clone()
    out[:, -1] = out[:, -2]
    return out


def _soft_bounce_back(
    f: torch.Tensor, mask: torch.Tensor, w: float, opp: torch.Tensor
) -> torch.Tensor:
    """Soft bounce-back: at masked cells replace f by w*f + (1-w)*f_opp.

    ``w = 0`` reduces exactly to the hard half-way bounce-back, so the hard
    and soft arms differ only by the weight.
    """
    f_opp = f[opp]
    mixed = w * f + (1.0 - w) * f_opp
    m = mask.unsqueeze(0).to(f.dtype)
    return f * (1.0 - m) + mixed * m


def _boundary_force(
    f: torch.Tensor, mask: torch.Tensor, c: torch.Tensor, opp: torch.Tensor
) -> torch.Tensor:
    """Momentum-exchange force on the obstacle (lattice units, dt = 1).

    F_i = sum over surface cells, sum over k of (f_k - f_opp(k)) * c_{k,i}.
    """
    f_opp = f[opp]
    delta = (f - f_opp) * mask.unsqueeze(0).to(f.dtype)
    return torch.einsum("k...,kj->j", delta, c.to(f.dtype))


def run_arm(
    *,
    nx: int,
    ny: int,
    nz: int,
    radius: float,
    u_in: float,
    re: float,
    warm: int,
    steps: int,
    soft_w: float,
    hard: bool,
    seed: int,
    device: torch.device,
) -> dict:
    """Run one wall-treatment arm and return its drag statistics."""
    torch.manual_seed(seed)
    c = C.to(device)
    opp = OPPOSITE.to(device)
    rho0 = 1.0

    # --- geometry: channel + sphere obstacle (voxelized / staircase) ---
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
    obstacle = sphere_mask(nx, ny, nz, cx, cy, cz, radius, device)
    wall = make_channel_wall_mask_3d(nz, ny, nx, obstacle, device)

    # --- viscosity / relaxation time from the resolved Reynolds number ---
    diameter = 2.0 * radius
    nu = u_in * diameter / re
    tau = 3.0 * nu + 0.5

    # --- initial field: uniform equilibrium (rho0, u_in, 0, 0) ---
    shape = (nz, ny, nx)
    f = equilibrium3d(
        torch.full(shape, rho0, device=device, dtype=torch.float32),
        torch.full(shape, u_in, device=device, dtype=torch.float32),
        torch.zeros(shape, device=device, dtype=torch.float32),
        torch.zeros(shape, device=device, dtype=torch.float32),
        device=device,
    )

    def step() -> torch.Tensor:
        nonlocal f
        f = collide_bgk3d(f, tau)
        f = stream3d(f)
        f = _copy_outlet(f)
        f = _equilibrium_inlet(f, u_in, rho0, c)
        f = free_slip_cells_3d(f, wall)
        # momentum-exchange force from the INCOMING (pre-bounce-back) populations
        F = _boundary_force(f, obstacle, c, opp)
        if hard:
            f = bounce_back_cells_3d(f, obstacle)
        else:
            # The soft operator transmits only (1-w) of the pre-operator
            # momentum exchange to the wall: f_post = w f + (1-w) f_opp, so the
            # wall impulse is sum c_k (f - f_post) = (1-w) sum c_k (f - f_opp).
            F = (1.0 - soft_w) * F
            f = _soft_bounce_back(f, obstacle, soft_w, opp)
        return F

    # warm-up (no statistics)
    for _ in range(warm):
        step()

    # sampling window
    fx_hist = []
    t0 = time.perf_counter()
    for _ in range(steps):
        F = step()
        fx_hist.append(float(F[0]))
    wall_s = time.perf_counter() - t0

    fx = torch.tensor(fx_hist, dtype=torch.float64)
    fx_mean = float(fx.mean().item())
    fx_std = float(fx.std(correction=1).item())
    n = len(fx_hist)
    ci95 = 1.96 * fx_std / math.sqrt(n) if n > 1 else 0.0

    a_proj = math.pi * radius * radius
    q = 0.5 * rho0 * u_in * u_in
    cd = fx_mean / (q * a_proj)

    return {
        "arm": "hard_noslip" if hard else "soft_bounceback",
        "soft_w": 0.0 if hard else soft_w,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "radius": radius,
        "u_in": u_in,
        "re": re,
        "nu": nu,
        "tau": tau,
        "warm": warm,
        "steps": steps,
        "seed": int(seed),
        "fx_mean": fx_mean,
        "fx_std": fx_std,
        "fx_ci95": ci95,
        "a_proj": a_proj,
        "cd": cd,
        "wall_s": wall_s,
        "s_per_step": wall_s / max(steps, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nx", type=int, default=40)
    ap.add_argument("--ny", type=int, default=28)
    ap.add_argument("--nz", type=int, default=28)
    ap.add_argument("--radius", type=float, default=4.0)
    ap.add_argument("--u-in", type=float, default=0.05)
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--warm", type=int, default=150)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--soft-w", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    hard_res = run_arm(
        nx=args.nx, ny=args.ny, nz=args.nz, radius=args.radius, u_in=args.u_in,
        re=args.re, warm=args.warm, steps=args.steps, soft_w=args.soft_w,
        hard=True, seed=args.seed, device=device,
    )
    soft_res = run_arm(
        nx=args.nx, ny=args.ny, nz=args.nz, radius=args.radius, u_in=args.u_in,
        re=args.re, warm=args.warm, steps=args.steps, soft_w=args.soft_w,
        hard=False, seed=args.seed, device=device,
    )

    ratio = soft_res["cd"] / hard_res["cd"] if hard_res["cd"] != 0 else float("nan")
    result = {
        "task_key": "theme-siteadapt-1230-2358-30",
        "description": "soft-vs-hard wall-treatment drag comparison (self-contained)",
        "hard": hard_res,
        "soft": soft_res,
        "ratio_soft_over_hard": ratio,
        "direction": "soft>hard" if ratio > 1.0 else ("hard>soft" if ratio < 1.0 else "equal"),
        "reference": {
            "source": "SUBOFF accuracy campaign known fact (L=60, Re=1000)",
            "cd_soft": 0.1442,
            "cd_hard": 0.0741,
            "ratio": 1.94,
            "note": "full-scale reproduction requires the production wall-model runner at L=60",
        },
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
