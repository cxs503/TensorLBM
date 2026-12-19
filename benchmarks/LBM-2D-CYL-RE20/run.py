"""LBM-2D-CYL-RE20 — half-way bounce-back (MEM) cylinder drag at Re=20.

Primary boundary: half-way bounce-back (per-link momentum ledger).  The
BFL (interpolated bounce-back) curved boundary is retained as an alternative
(--boundary bfl); at q=1/2 the BFL per-link ledger reduces exactly to the
half-way Ladd expression, so the two share the same force estimator.
    -> Zou/He inlet + zero-gradient outlet -> slip top/bottom

and evaluates the specified BFL per-link momentum ledger.  For a cut link
``x_f -- x_s`` with lattice direction ``c_i``, the force on the stationary
cylinder is ``c_i * (f_i(x_s) + f_opp(i)(x_s))``.  At ``q=1/2`` this reduces
exactly to the usual halfway-bounce-back Ladd expression ``2*c_i*f_i``.

The BFL operator is applied only on a small patch around the cylinder.  The
patch has a two-cell fluid margin, so the library operator's periodic rolls
cannot create spurious cut links at the patch boundary.  This is an execution
optimisation only; the boundary operator and force ledger are unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensorlbm.boundaries import (
    bounce_back_cells,
    zou_he_inlet_velocity,
)
from tensorlbm.boundary.interpolated_bounce_back import interpolated_bounce_back
from tensorlbm.d2q9 import OPPOSITE, C, equilibrium, macroscopic
from tensorlbm.solver import collide_bgk, stream

CKPT_NAME = "checkpoint.npz"
REF_CD = 2.05
REL_TOL = 0.08


def _block_spread(values: np.ndarray, n_blocks: int = 4) -> float:
    """Relative spread of consecutive block means (steady-state diagnostic)."""
    if len(values) < 2 * n_blocks:
        return float("nan")
    edges = np.linspace(0, len(values), n_blocks + 1, dtype=int)
    means = np.array([values[edges[i] : edges[i + 1]].mean() for i in range(n_blocks)])
    return float((means.max() - means.min()) / abs(means.mean()))


def _geometry(D: int, device: torch.device) -> dict[str, Any]:
    Re = 20.0
    u_in = 0.05
    nu = u_in * D / Re
    tau = 0.5 + 3.0 * nu
    nx, ny = int(25 * D), int(12 * D)
    cx, cy = 5.0 * D, ny / 2.0
    radius = D / 2.0
    # Keep the analytic wall and voxel mask consistent.  The tiny inset avoids
    # exact-zero SDF values on lattice centres for even D.
    wall_radius = radius - 0.01
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=device, dtype=torch.float32),
        torch.arange(nx, device=device, dtype=torch.float32),
        indexing="ij",
    )
    sdf = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - wall_radius
    solid = sdf < 0.0
    fluid = ~solid

    # BFL only modifies cells within one lattice link of the cylinder.  A
    # one-diameter fluid margin is deliberately conservative for the library
    # operator's roll-based stencil.
    x0, x1 = int(cx - D), int(cx + D + 1)
    y0, y1 = int(cy - D), int(cy + D + 1)
    patch = (slice(y0, y1), slice(x0, x1))
    sdf_p = sdf[patch]
    solid_p = solid[patch]
    fluid_p = fluid[patch]

    c = C.to(device=device, dtype=torch.float32)
    opp = OPPOSITE.to(device=device, dtype=torch.int64)
    cut_links: list[dict[str, Any]] = []
    for i in range(1, 9):
        d = int(opp[i].item())
        shift = tuple(int(v) for v in reversed(c[i].tolist()))
        link = fluid_p & torch.roll(solid_p, tuple(-v for v in shift), dims=(0, 1))
        target = torch.roll(link, shift, dims=(0, 1))
        sy, sx = torch.nonzero(target, as_tuple=True)
        cut_links.append(
            {
                "i": i,
                "d": d,
                "sy": sy,
                "sx": sx,
                "cx": float(c[i, 0].item()),
                "cy": float(c[i, 1].item()),
            }
        )

    return {
        "Re": Re,
        "u_in": u_in,
        "nu": nu,
        "tau": tau,
        "nx": nx,
        "ny": ny,
        "cx": cx,
        "cy": cy,
        "radius": radius,
        "wall_radius": wall_radius,
        "solid": solid,
        "sdf": sdf,
        "patch": patch,
        "sdf_p": sdf_p,
        "solid_p": solid_p,
        "c": c,
        "opp": opp,
        "cut_links": cut_links,
    }


def _force_ledger(
    f_new: torch.Tensor,
    f_out: torch.Tensor,
    cut_links: list[dict[str, Any]],
    patch: tuple[slice, slice],
) -> tuple[torch.Tensor, torch.Tensor]:
    """BFL per-link momentum ledger on the precomputed cut-link set."""
    fx = torch.zeros((), dtype=f_new.dtype, device=f_new.device)
    fy = torch.zeros((), dtype=f_new.dtype, device=f_new.device)
    new_p = f_new[(slice(None),) + patch]
    out_p = f_out[(slice(None),) + patch]
    for link in cut_links:
        sy, sx = link["sy"], link["sx"]
        momentum = new_p[link["i"], sy, sx] + out_p[link["d"], sy, sx]
        fx = fx + link["cx"] * momentum.sum()
        fy = fy + link["cy"] * momentum.sum()
    return fx, fy


def run(
    D: int,
    steps: int,
    out_dir: Path,
    *,
    boundary: str = "bb",
    threads: int = 1,
    checkpoint_every: int = 5000,
    resume: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Run the Re=20 cylinder case and return the JSON-safe result record."""
    if D < 4:
        raise ValueError(f"D must be >= 4, got {D}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if boundary not in {"bfl", "bb"}:
        raise ValueError(f"boundary must be 'bfl' or 'bb', got {boundary!r}")
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    torch.set_num_threads(threads)

    device = torch.device("cpu")
    geo = _geometry(D, device)
    solid = geo["solid"]
    nx, ny, u_in = geo["nx"], geo["ny"], geo["u_in"]
    tau = geo["tau"]
    patch = geo["patch"]
    cut_links = geo["cut_links"]
    n_cut_links = sum(len(link["sy"]) for link in cut_links)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / CKPT_NAME
    start_step = 0
    fx_h: list[float] = []
    fy_h: list[float] = []
    if resume and ckpt_path.exists():
        ck = np.load(ckpt_path)
        f = torch.from_numpy(ck["f"].astype(np.float32))
        start_step = int(ck["step"])
        fx_h = [float(v) for v in ck["fx"]]
        fy_h = [float(v) for v in ck["fy"]]
        if progress:
            print(f"[resume] from step {start_step} ({len(fx_h)} force samples)", flush=True)
    else:
        rho0 = torch.ones((ny, nx), device=device, dtype=torch.float32)
        f = equilibrium(
            rho0,
            torch.full_like(rho0, u_in),
            torch.zeros_like(rho0),
        )
        f_rest = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))
        f = torch.where(solid.unsqueeze(0), f_rest, f)

    t0 = time.time()
    bfl_report = None
    for step in range(start_step + 1, steps + 1):
        # Frozen-solid convention: interior solid populations do not evolve;
        # only the BFL cut-link outgoing populations are rewritten.
        before = f
        collided = collide_bgk(f, tau)
        f_pre = torch.where(solid.unsqueeze(0), before, collided)
        f_new = stream(f_pre)

        if boundary == "bfl":
            f_out = f_new.clone()
            f_patch, bfl_report = interpolated_bounce_back(
                f_new[(slice(None),) + patch],
                f_pre[(slice(None),) + patch],
                geo["sdf_p"],
                geo["solid_p"],
                geo["c"],
                geo["opp"],
                return_report=True,
            )
            f_out[(slice(None),) + patch] = f_patch
        else:
            f_out = bounce_back_cells(f_new, solid)

        fx, fy = _force_ledger(f_new, f_out, cut_links, patch)

        f = zou_he_inlet_velocity(f_out, u_in)
        # Convective (zero-gradient) outlet, matching the case specification.
        f[:, :, -1] = f[:, :, -2]
        f[:, 0, :] = f[:, 1, :]
        f[:, -1, :] = f[:, -2, :]

        fx_h.append(float(fx.item()))
        fy_h.append(float(fy.item()))

        if checkpoint_every > 0 and step % checkpoint_every == 0:
            np.savez_compressed(
                ckpt_path,
                f=f.cpu().numpy(),
                step=step,
                fx=np.asarray(fx_h, dtype=np.float64),
                fy=np.asarray(fy_h, dtype=np.float64),
            )
        if progress and step % 2000 == 0:
            done = step - start_step
            rate = done / max(time.time() - t0, 1e-9)
            eta = (steps - step) / max(rate, 1e-9)
            print(
                f"[D={D} {boundary}] step {step}/{steps} "
                f"{rate:.2f} steps/s, ETA {eta / 60:.1f} min",
                flush=True,
            )
        if step % 1000 == 0 and not bool(torch.isfinite(f).all().item()):
            raise RuntimeError(f"non-finite populations at step {step} (D={D}, {boundary})")

    elapsed = time.time() - t0
    if not bool(torch.isfinite(f).all().item()):
        raise RuntimeError(f"D={D}: non-finite populations after {steps} steps")

    q_dyn = 0.5 * u_in * u_in * D
    cd = np.asarray(fx_h, dtype=np.float64) / q_dyn
    cl = np.asarray(fy_h, dtype=np.float64) / q_dyn
    w0 = max(0, len(cd) - 2000)
    cd_mean = float(cd[w0:].mean())
    cd_std = float(cd[w0:].std())
    cd_last1000 = float(cd[-1000:].mean())
    cd_last4000 = float(cd[-4000:].mean())
    drift = _block_spread(cd[-2000:])
    half = max(1, len(cd[-2000:]) // 2)
    half_diff = float(abs(cd[-2000:][-half:].mean() - cd[-2000:][:-half].mean()))
    rel_error = abs(cd_mean - REF_CD) / REF_CD

    rho, ux, uy = macroscopic(f)
    np.savez_compressed(
        out_dir / "series.npz",
        cd=cd,
        cl=cl,
        step=np.arange(1, len(cd) + 1, dtype=np.int64),
    )
    np.savez_compressed(
        out_dir / "fields.npz",
        rho=rho.cpu().numpy(),
        ux=ux.cpu().numpy(),
        uy=uy.cpu().numpy(),
        solid=solid.cpu().numpy(),
    )
    np.savez_compressed(
        ckpt_path,
        f=f.cpu().numpy(),
        step=steps,
        fx=np.asarray(fx_h, dtype=np.float64),
        fy=np.asarray(fy_h, dtype=np.float64),
    )

    result: dict[str, Any] = {
        "code": "LBM-2D-CYL-RE20",
        "D": D,
        "steps": steps,
        "boundary": boundary,
        "threads": threads,
        "cd_mean": cd_mean,
        "cd_std": cd_std,
        "cd_last1000": cd_last1000,
        "cd_last4000": cd_last4000,
        "cl_mean": float(cl[w0:].mean()),
        "cl_std": float(cl[w0:].std()),
        "steady_block_spread": drift,
        "steady_half_mean_abs_diff": half_diff,
        "ref_cd": REF_CD,
        "rel_error": rel_error,
        "tolerance": REL_TOL,
        "passed": rel_error <= REL_TOL,
        "elapsed_s": elapsed,
        "n_solid_cells": int(solid.sum().item()),
        "n_cut_links": n_cut_links,
        "bfl_report": None
        if bfl_report is None
        else {
            "cut_links": bfl_report.cut_links,
            "interpolated_links": bfl_report.interpolated_links,
            "fallback_links": bfl_report.fallback_links,
            "q_min": bfl_report.q_min,
            "q_max": bfl_report.q_max,
            "q_mean": bfl_report.q_mean,
        },
        "force_estimator": "BFL per-link momentum ledger"
        if boundary == "bfl"
        else "halfway-bounce-back per-link momentum ledger",
        "geometry": {
            "nx": nx,
            "ny": ny,
            "cylinder_center": [geo["cx"], geo["cy"]],
            "diameter_lattice": D,
            "wall_radius_lattice": geo["wall_radius"],
            "blockage": D / ny,
            "u_in": u_in,
            "nu": geo["nu"],
            "tau": tau,
            "mach": u_in * math.sqrt(3.0),
        },
    }
    with open(out_dir / "results.json", "w") as fh:
        json.dump(result, fh, indent=2)

    if progress:
        print(
            f"[D={D} {boundary}] Cd = {cd_mean:.4f} +/- {cd_std:.4f} "
            f"(ref={REF_CD}, err={rel_error:.2%}, "
            f"{'PASS' if result['passed'] else 'FAIL'})",
            flush=True,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="LBM-2D-CYL-RE20 benchmark runner")
    parser.add_argument("--D", type=int, default=40, help="Cylinder diameter in lattice units")
    parser.add_argument("--steps", type=int, default=15000, help="Number of time steps")
    parser.add_argument("--out", default="runs/cyl_re20_D40", help="Output directory")
    parser.add_argument("--boundary", choices=["bfl", "bb"], default="bb")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(
        D=args.D,
        steps=args.steps,
        out_dir=Path(args.out),
        boundary=args.boundary,
        threads=args.threads,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
