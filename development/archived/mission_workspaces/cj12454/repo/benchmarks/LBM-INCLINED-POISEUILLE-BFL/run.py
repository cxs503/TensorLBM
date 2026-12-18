#!/usr/bin/env python3
"""Benchmark: LBM-INCLINED-POISEUILLE-BFL (R3).

Plane Poiseuille flow between two parallel no-slip plates whose normal is NOT a
lattice direction (wall slope m = 1/3).  Both branches of the Bouzidi /
Lallemand-Luo interpolated bounce-back (q < 1/2 and q >= 1/2) are exercised at
once because each wall cuts the vertical lattice links at fractional positions
q in {1/3, 2/3}.  The exact Navier-Stokes solution

    u(s) = G s (H - s) / (2 nu),      u_max = G H^2 / (8 nu)

is the reference.  A plain (halfway) bounce-back arm on the identical geometry
supplies the degraded-order control.

Geometry validity (R3 fix)
--------------------------
The streaming is periodic in x AND y (the domain is a torus).  A straight wall
``y = m x + c`` is a *closed* curve on that torus iff ``m*nx`` is an integer
multiple of ``ny`` (i.e. ``m*nx/ny in Z``).  Only then is the fluid band
``0 <= s <= H`` a *simple* (non-wrapped) channel for which the exact
Poiseuille profile is uniform along the channel and the reference applies.

The original case spec (nx=192, ny=128, m=1/3) gives ``m*nx/ny = 0.5``: the
wall closes only after two x-periods, the band is double-wrapped, and the
steady flow is NOT a simple Poiseuille flow (R2 measured u_max = 16.8% of the
exact value, non-uniform along x, and staircase backflow).  R3 therefore
enforces the closure condition at run time (``validate_geometry``) and uses
``ny = 64`` (so ``m*nx/ny = 1``) with ``nx = 192`` unchanged; the channel
still fits because the vertical wall separation ``H*sqrt(1+m^2) = 50.6 < 64``.

Implementation (reuse, no re-invention)
---------------------------------------
* Carrier: D2Q9 BGK (``tensorlbm.solver.collide_bgk``) + Guo body force
  (``s_i = 3 w_i (c_i . F)``, momentum source exactly ``F``).
* Streaming: ``tensorlbm.solver.stream`` (periodic in x and y, i.e. the domain
  is a torus; the inclined channel is a diagonal band that wraps around once).
* BFL arm: ``tensorlbm.boundary.interpolated_bounce_back.interpolated_bounce_back_2d``
  (2-point Bouzidi closure, ``alpha_bfl``), with the wall Dirichlet value
  ``u_w = Lambda- F = (tau - 1/2) F`` (OSS convention; for BGK ``Lambda- = 3 nu``).
* Staircase arm: ``tensorlbm.boundary.boundaries.bounce_back_cells`` (halfway).
* Velocity: physical (OSS) convention ``u = sum f c / rho - F/2``.

Usage
-----
    PYTHONPATH=src python3 benchmarks/LBM-INCLINED-POISEUILLE-BFL/run.py \
        --nx 192 --ny 64 --slope 0.3333333333 --H 24,48 --tau 1.0 --G 1e-5 \
        --steps 40000 --arm bfl,staircase \
        --out runs/LBM-INCLINED-POISEUILLE-BFL/results.json

    ... --test     # quick smoke test (small valid grid, few steps)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.boundary.interpolated_bounce_back import (  # noqa: E402
    interpolated_bounce_back_2d,
)
from tensorlbm.d2q9 import C as C9  # noqa: E402
from tensorlbm.d2q9 import W as W9  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

DT = torch.float64


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def validate_geometry(nx: int, ny: int, m: float, H: float) -> dict:
    """Validate that the inclined channel is a *simple* (non-wrapped) torus band.

    A straight wall ``y = m x + c`` is a closed curve on the (x,y)-periodic
    torus iff ``m*nx`` is an integer multiple of ``ny``.  Only then is the
    fluid band ``0 <= s <= H`` a simple channel for which the exact Poiseuille
    profile is uniform along the channel.  We also require the channel to fit:
    the vertical wall separation ``H*sqrt(1+m^2)`` must be strictly less than
    ``ny`` so the band does not overlap itself.

    Returns a dict with the closure ratio and fit margin (for the report).
    Raises ``ValueError`` with an actionable message if the geometry is invalid.
    """
    mx = m * nx
    ratio = mx / ny
    k = round(ratio)
    if k < 1 or abs(ratio - k) > 1e-9:
        raise ValueError(
            f"invalid inclined-channel geometry: m*nx/ny = {ratio:.6f} is not a "
            f"positive integer, so the wall y=m*x+c is NOT a closed curve on the "
            f"(x,y)-periodic torus and the fluid band is double-wrapped (the exact "
            f"Poiseuille reference is inapplicable). Choose nx, ny, m with "
            f"m*nx = k*ny (k>=1 integer). Here m*nx={mx:.6g}, ny={ny}."
        )
    vert_sep = H * math.sqrt(1.0 + m * m)
    if vert_sep >= ny:
        raise ValueError(
            f"invalid inclined-channel geometry: vertical wall separation "
            f"H*sqrt(1+m^2) = {vert_sep:.6g} >= ny = {ny}; the band overlaps "
            f"itself on the torus. Increase ny (keeping m*nx = k*ny)."
        )
    return {
        "closure_ratio": float(ratio),
        "closure_k": int(k),
        "vertical_separation": float(vert_sep),
        "fit_margin": float(ny - vert_sep),
    }


def setup_channel(nx: int, ny: int, m: float, H: float):
    """Inclined channel on a torus (periodic in x and y).

    The wall-normal coordinate is ``s = (y - m x) / sqrt(1 + m^2)``; the fluid
    is the diagonal band ``0 <= s <= H``.  The signed distance to the band
    boundary (positive in the fluid, negative in the solid) is
    ``sdf = min(s, H - s)``.

    Returns ``(sdf, solid, s, tangent)`` where ``tangent = (1, m)/sqrt(1+m^2)``.
    """
    norm = math.sqrt(1.0 + m * m)
    tx, ty = 1.0 / norm, m / norm
    y = torch.arange(ny, dtype=DT).view(ny, 1)
    x = torch.arange(nx, dtype=DT).view(1, nx)
    s = (y - m * x) / norm
    fluid = (s >= 0.0) & (s <= H)
    sdf = torch.minimum(s, H - s)
    sdf = torch.where(fluid, sdf.clamp(min=1e-9), -sdf.abs().clamp(min=1e-9))
    solid = ~fluid
    return sdf, solid, s, (tx, ty)


def force_source(fx: float, fy: float, shape: tuple[int, int]) -> torch.Tensor:
    """Guo momentum source ``s_i = 3 w_i (c_i . F)``; ``sum_i s_i c_i = F``."""
    out = torch.zeros((9,) + shape, dtype=DT)
    for i in range(9):
        ci = C9[i].to(DT)
        out[i] = 3.0 * float(W9[i]) * (ci[0] * fx + ci[1] * fy)
    return out


# --------------------------------------------------------------------------- #
# time march
# --------------------------------------------------------------------------- #
def run_arm(
    nx: int,
    ny: int,
    m: float,
    H: float,
    tau: float,
    G: float,
    steps: int,
    arm: str,
    track_from: int = 0,
) -> dict:
    nu = (tau - 0.5) / 3.0
    geom = validate_geometry(nx, ny, m, H)
    sdf, solid, s, (tx, ty) = setup_channel(nx, ny, m, H)
    fluid = ~solid

    # body force per unit mass along the wall tangent
    fx, fy = G * tx, G * ty
    src = force_source(fx, fy, (ny, nx))
    # wall Dirichlet value (OSS): u_w = Lambda- F, Lambda- = 3 nu for BGK
    lam_m = 3.0 * nu
    wall_vx = lam_m * fx
    wall_vy = lam_m * fy
    wall_velocity = torch.zeros((ny, nx, 2), dtype=DT)
    wall_velocity[..., 0] = wall_vx
    wall_velocity[..., 1] = wall_vy

    rho0 = torch.ones((ny, nx), dtype=DT)
    f = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))

    def step_once(f: torch.Tensor) -> torch.Tensor:
        f_pre = collide_bgk(f, tau) + src
        f_st = stream(f_pre)
        if arm == "bfl":
            return interpolated_bounce_back_2d(f_st, f_pre, sdf, solid, wall_velocity=wall_velocity)
        return bounce_back_cells(f_st, solid)

    # physical velocity along the wall tangent: u_t = (sum f c / rho - F/2) . t
    def u_t_of(f: torch.Tensor) -> torch.Tensor:
        rho, ux, uy = macroscopic(f)
        ux = ux - 0.5 * fx
        uy = uy - 0.5 * fy
        return ux * tx + uy * ty

    u_max_hist: list[float] = []
    t0 = time.time()
    for step in range(steps):
        f = step_once(f)
        if step >= track_from:
            u_t = u_t_of(f)
            u_max_hist.append(float(u_t[fluid].max().item()))

    u_t = u_t_of(f)
    u_max = float(u_t[fluid].max().item())

    # exact solution
    u_exact = G * s * (H - s) / (2.0 * nu)
    u_exact = torch.where(fluid, u_exact, torch.zeros_like(u_exact))
    u_exact_max = float(u_exact.max().item())
    u_profile_ratio = u_max / u_exact_max if u_exact_max > 0 else 0.0

    # binned profile error e_H = max_bin |u_t - u_exact| / u_max
    nb = max(int(H), 8)
    edges = torch.linspace(0.0, H, nb + 1)
    s_fluid = s[fluid]
    u_fluid = u_t[fluid]
    u_exact_fluid = u_exact[fluid]
    e_H = 0.0
    profile = []
    for k in range(nb):
        lo, hi = float(edges[k]), float(edges[k + 1])
        mask = (s_fluid >= lo) & (s_fluid < hi)
        if int(mask.sum()) == 0:
            continue
        sc = 0.5 * (lo + hi)
        u_num = float(u_fluid[mask].mean().item())
        u_ana = float(u_exact_fluid[mask].mean().item())
        e_H = max(e_H, abs(u_num - u_ana) / u_max if u_max > 0 else 0.0)
        profile.append({"s": sc, "u_num": u_num, "u_ana": u_ana})

    # wall shear stress from the velocity gradient at the wall (finite diff)
    # du/ds at s=0 is G H / (2 nu) exactly; numerically fit the near-wall slope.
    near = (s_fluid >= 0.0) & (s_fluid <= 1.5)
    if int(near.sum()) >= 2:
        s_near = s_fluid[near]
        u_near = u_fluid[near]
        # linear fit u = a s + b over the near-wall band
        A = torch.stack([s_near, torch.ones_like(s_near)], dim=1)
        sol = torch.linalg.lstsq(A, u_near)[0]
        du_ds_wall = float(sol[0].item())
        tau_w = nu * du_ds_wall
    else:
        du_ds_wall = 0.0
        tau_w = 0.0
    tau_w_exact = G * H / 2.0
    wall_shear_ratio = tau_w / tau_w_exact if tau_w_exact > 0 else 0.0

    # stationarity: relative change of u_max over the tracked window
    if len(u_max_hist) >= 2:
        u_max_arr = torch.tensor(u_max_hist, dtype=DT)
        stationarity_rel = float((u_max_arr.max() - u_max_arr.min()) / u_max_arr.mean())
    else:
        stationarity_rel = 0.0

    return {
        "H": H,
        "arm": arm,
        "nu": nu,
        "geometry": geom,
        "u_max": u_max,
        "u_exact_max": u_exact_max,
        "u_profile_ratio": u_max / u_exact_max if u_exact_max > 0 else 0.0,
        "e_H": e_H,
        "wall_shear_ratio": wall_shear_ratio,
        "du_ds_wall": du_ds_wall,
        "du_ds_wall_exact": G * H / (2.0 * nu),
        "stationarity_rel": stationarity_rel,
        "steps": steps,
        "wall_time_s": time.time() - t0,
        "profile": profile,
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    # R3: ny default 128 -> 64 so that m*nx/ny = (1/3)*192/64 = 1 (closed wall,
    # simple non-wrapped channel).  See module docstring "Geometry validity".
    p.add_argument("--nx", type=int, default=192)
    p.add_argument("--ny", type=int, default=64)
    p.add_argument("--slope", type=float, default=1.0 / 3.0)
    p.add_argument("--H", type=str, default="24,48")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--G", type=float, default=1e-5)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--arm", type=str, default="bfl,staircase")
    p.add_argument(
        "--track", type=int, default=2000, help="track u_max over the last N steps for stationarity"
    )
    p.add_argument("--out", type=str, default="runs/LBM-INCLINED-POISEUILLE-BFL/results.json")
    p.add_argument(
        "--test", action="store_true", help="quick smoke test (small valid grid, few steps)"
    )
    args = p.parse_args(argv)

    if args.test:
        # valid small geometry: m*nx/ny = (1/3)*48/16 = 1, H*sqrt(1+m^2)=12.6<16
        args.nx, args.ny = 48, 16
        args.steps = 200
        args.H = "12"
        args.arm = "bfl,staircase"
        args.out = "runs/LBM-INCLINED-POISEUILLE-BFL/results_test.json"

    H_list = [float(h) for h in args.H.split(",")]
    arms = [a.strip() for a in args.arm.split(",")]

    # fail fast on an invalid (wrapped) geometry before spending any steps
    for H in H_list:
        validate_geometry(args.nx, args.ny, args.slope, H)

    results: dict[str, dict] = {}
    for H in H_list:
        for arm in arms:
            print(f"Running H={H:g}, arm={arm} ...", flush=True)
            r = run_arm(
                args.nx,
                args.ny,
                args.slope,
                H,
                args.tau,
                args.G,
                args.steps,
                arm,
                track_from=args.steps - args.track,
            )
            key = f"H{int(H)}_{arm}"
            results[key] = r
            print(
                f"  u_max={r['u_max']:.6e}  ratio={r['u_profile_ratio']:.5f}  "
                f"e_H={r['e_H']:.3e}  shear={r['wall_shear_ratio']:.4f}  "
                f"stat={r['stationarity_rel']:.2e}  t={r['wall_time_s']:.1f}s",
                flush=True,
            )

    # convergence order p = log2(e_24 / e_48) per arm
    orders: dict[str, float] = {}
    for arm in arms:
        k24, k48 = f"H24_{arm}", f"H48_{arm}"
        if k24 in results and k48 in results:
            e24, e48 = results[k24]["e_H"], results[k48]["e_H"]
            if e24 > 0 and e48 > 0:
                orders[arm] = math.log2(e24 / e48)
    results["_orders"] = orders

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}")
    print(f"Convergence orders: {orders}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
