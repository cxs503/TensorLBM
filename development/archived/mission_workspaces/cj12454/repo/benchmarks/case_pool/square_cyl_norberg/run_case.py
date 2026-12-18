#!/usr/bin/env python3
"""CASE-LBM-SQUARE-CYL-NORBERG — flow past a square cylinder, Re = U*D/nu = 200, blockage D/H = 1/20.

Reference: Norberg (1993), J. Wind Eng. Ind. Aerodyn. 49:187-198,
DOI:10.1016/0167-6105(93)90014-f (square-cylinder experimental benchmark).
Acceptance (feature_ledger): St within 8 %, mean Cd within 10 % of Norberg 1993.

Same repository-verified solver chain as ``benchmarks/case_pool/karman_re100``
(library primitives only, zero hand-written collide/stream/equilibrium):

    collide_mrt(tau_field)  ->  stream  ->  compute_obstacle_forces (Ladd MEM)
    ->  far_field_bc_2d(inlet/lateral Dirichlet, zero-gradient outlet,
       obstacle half-way bounce-back)

with a downstream viscous sponge ``tau_field = tau*(1 + alpha*sigma)``
(``make_sponge_strength``) and a two-period transverse-velocity seeding at the
inlet so shedding starts deterministically instead of from round-off.

Only the obstacle mask differs from the circular-cylinder case: a boolean
square mask (side D) replaces ``cylinder_mask``.

Long runs are checkpointed (``--checkpoint-every``) and can be resumed with
``--resume`` so a node crash loses at most one checkpoint interval.

Reduction (identical estimator to the verified case):
  * Cd = mean(Fx) / (0.5 * rho * u_in^2 * D) over the analysis window,
  * St = spectral peak of the lift signal (Hann window + parabolic peak
    interpolation), cross-checked by hysteretic zero crossings.

Usage::

    PYTHONPATH=src python3 benchmarks/case_pool/square_cyl_norberg/run_case.py \
        --D 20 --domain 24x20 --u-in 0.1 --re 200 --steps 20000 \
        --out runs/square_cyl_norberg
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tensorlbm.boundaries import (
    compute_obstacle_forces,
    far_field_bc_2d,
    make_sponge_strength,
)
from tensorlbm.d2q9 import equilibrium
from tensorlbm.solver import collide_mrt, stream

SPONGE_D = 6.0  # absorbing-layer width, in diameters
SPONGE_ALPHA = 10.0  # tau_eff = tau (1 + alpha sigma)
ST_SEED = 0.13  # seeding frequency (Norberg 1993 St at Re=200)
SEED_AMPL = 0.10  # transverse velocity amplitude / u_in
SEED_PERIODS = 2.0
CKPT_NAME = "checkpoint.npz"


def square_mask(
    nx: int, ny: int, x0: int, y0: int, side: int, device: torch.device
) -> torch.Tensor:
    """Boolean mask for a square obstacle with corners (x0, y0) and (x0+side, y0+side)."""
    xx = torch.arange(nx, device=device).view(1, -1)
    yy = torch.arange(ny, device=device).view(-1, 1)
    return (xx >= x0) & (xx < x0 + side) & (yy >= y0) & (yy < y0 + side)


def strouhal_from_lift(lift: np.ndarray, dt: float, diameter: float, u_inf: float):
    """Spectral Strouhal number (Hann window + parabolic peak) and zero-crossing check."""
    signal = lift - lift.mean()
    if signal.size < 256:
        return float("nan"), float("nan")
    spec = np.abs(np.fft.rfft(signal * np.hanning(signal.size)))
    k = int(np.argmax(spec[1:])) + 1
    delta = 0.0
    if 0 < k < spec.size - 1:
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        den = a - 2.0 * b + c
        if abs(den) > 1e-30:
            delta = float(0.5 * (a - c) / den)
    st = float((k + delta) / signal.size * dt * diameter / u_inf)
    # hysteretic crossings for an independent period estimate
    thr = 0.25 * float(np.abs(signal).max())
    sig = np.where(signal >= thr, 1, np.where(signal <= -thr, -1, 0))
    idx = np.where(sig != 0, np.arange(sig.size), -1)
    last = np.maximum.accumulate(idx)
    state = np.where(last >= 0, sig[np.maximum(last, 0)], 0)
    cross = np.where((state[:-1] < 0) & (state[1:] > 0))[0] + 1
    st_cross = float("nan")
    if len(cross) >= 3:
        st_cross = float(diameter / (u_inf * float(np.median(np.diff(cross)))))
    return st, st_cross


def run(
    D: int,
    ld: float,
    hd: float,
    u_in: float,
    re: float,
    steps: int,
    warmup_frac: float,
    out_dir: Path,
    nthreads: int = 8,
    snapshot: bool = True,
    checkpoint_every: int = 1000,
    resume: bool = False,
):
    torch.set_num_threads(nthreads)
    device = torch.device("cpu")
    nx, ny = int(ld * D), int(hd * D)
    nu = u_in * D / re
    tau = 0.5 + 3.0 * nu
    x_cyl, y_cyl = 8.0 * D, ny / 2.0

    # square obstacle, side D, centred at (x_cyl, y_cyl)
    x0, y0 = int(x_cyl - D / 2.0), int(y_cyl - D / 2.0)
    mask = square_mask(nx, ny, x0, y0, D, device)

    sigma = make_sponge_strength(
        ny, nx, int(nx - SPONGE_D * D), int(SPONGE_D * D), power=2.0, device=device
    )
    tau_field = tau * (1.0 + SPONGE_ALPHA * sigma)

    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    fx_hist: list[float] = []
    fy_hist: list[float] = []
    ckpt_path = out_dir / CKPT_NAME
    if resume and ckpt_path.exists():
        ck = np.load(ckpt_path)
        f = torch.from_numpy(ck["f"].astype(np.float32))
        start_step = int(ck["step"])
        fx_hist = [float(v) for v in ck["fx"]]
        fy_hist = [float(v) for v in ck["fy"]]
        print(f"[resume] from step {start_step} ({len(fx_hist)} force samples)", flush=True)
    else:
        rho0 = torch.ones((ny, nx), device=device)
        f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))

    omega_seed = 2.0 * math.pi * ST_SEED * u_in / D
    seed_steps = int(round(SEED_PERIODS * D / (ST_SEED * u_in)))
    uy_amp = SEED_AMPL * u_in

    t0 = time.time()
    for step in range(start_step + 1, steps + 1):
        f = collide_mrt(f, tau, tau_field=tau_field)
        f = stream(f)
        fx, fy = compute_obstacle_forces(f, mask)  # post-stream, pre-bounce-back
        f = far_field_bc_2d(f, u_in, mask)
        if step <= seed_steps:
            uy_val = uy_amp * math.sin(omega_seed * step)
            uy_col = torch.full((ny, 1), uy_val, device=device, dtype=f.dtype)
            f[:, :, 0] = equilibrium(
                torch.ones((ny, 1), device=device, dtype=f.dtype),
                torch.full((ny, 1), u_in, device=device, dtype=f.dtype),
                uy_col,
            )[:, :, 0]
        fx_hist.append(fx.item())
        fy_hist.append(fy.item())
        if 0 < checkpoint_every and step % checkpoint_every == 0 and step < steps:
            np.savez_compressed(
                ckpt_path,
                f=f.cpu().numpy(),
                step=step,
                fx=np.asarray(fx_hist, dtype=np.float64),
                fy=np.asarray(fy_hist, dtype=np.float64),
            )
    elapsed = time.time() - t0
    if not bool(torch.isfinite(f).all().item()):
        raise RuntimeError(f"D={D}: non-finite populations after {steps} steps")

    fx_np = np.asarray(fx_hist, dtype=np.float64)
    fy_np = np.asarray(fy_hist, dtype=np.float64)
    q_dyn = 0.5 * u_in * u_in * D  # rho = 1, D in lattice units
    w0 = int(warmup_frac * steps)
    cd_series, cl_series = fx_np / q_dyn, fy_np / q_dyn
    cd_mean = float(cd_series[w0:].mean())
    cl_amp = float(np.abs(cl_series[w0:] - cl_series[w0:].mean()).max())
    st, st_cross = strouhal_from_lift(cl_series[w0:], 1.0, D, u_in)

    # reference comparison (Norberg 1993, Re=200)
    refs = json.loads((Path(__file__).resolve().parent / "refs.json").read_text())
    ref_st, ref_cd = float(refs["ref"]["st"]), float(refs["ref"]["cd"])
    tol_st, tol_cd = float(refs["tolerance"]["st"]), float(refs["tolerance"]["cd"])
    err_st = abs(st - ref_st) / ref_st if math.isfinite(st) else float("nan")
    err_cd = abs(cd_mean - ref_cd) / ref_cd
    verdict = {
        "st": bool(err_st < tol_st) if math.isfinite(err_st) else False,
        "cd": bool(err_cd < tol_cd),
    }

    np.savez_compressed(out_dir / f"series_D{D}.npz", cd=cd_series, cl=cl_series, analyze_from=w0)

    if snapshot:
        # vorticity and speed from the final field (post-processing only)
        rho = f.sum(0)
        ex = torch.tensor([0.0, 1, 0, -1, 0, 1, -1, -1, 1]).view(9, 1, 1)
        ey = torch.tensor([0.0, 0, 1, 0, -1, 1, 1, -1, -1]).view(9, 1, 1)
        mx = (f * ex).sum(0)
        my = (f * ey).sum(0)
        ux = (mx / rho).numpy()
        uy = (my / rho).numpy()
        uy[0, :] = u_in  # inlet column is the seeded equilibrium
        dvdx = np.gradient(uy, axis=1)
        dudy = np.gradient(ux, axis=0)
        np.savez_compressed(
            out_dir / f"field_D{D}.npz",
            ux=ux,
            uy=uy,
            vort=dvdx - dudy,
            x_cyl=x_cyl,
            y_cyl=y_cyl,
            D=D,
            u_in=u_in,
            x0=x0,
            y0=y0,
        )

    res = {
        "case": "CASE-LBM-SQUARE-CYL-NORBERG",
        "anchor": "CASE-LBM-SQUARE-CYL-NORBERG",
        "D": D,
        "nx": nx,
        "ny": ny,
        "steps": steps,
        "domain_D": [ld, hd],
        "blockage": D / (hd * D),
        "Re": re,
        "u_in": u_in,
        "nu_lb": nu,
        "tau": round(tau, 6),
        "ma": u_in / math.sqrt(1.0 / 3.0),
        "obstacle": {"type": "square", "x0": x0, "y0": y0, "side": D},
        "sponge": {
            "x0": int(nx - SPONGE_D * D),
            "width": int(SPONGE_D * D),
            "alpha": SPONGE_ALPHA,
            "power": 2.0,
        },
        "seed": {
            "st_seed": ST_SEED,
            "ampl_frac": SEED_AMPL,
            "periods": SEED_PERIODS,
            "steps": seed_steps,
        },
        "warmup_frac": warmup_frac,
        "analyze_from": w0,
        "cd": round(cd_mean, 4),
        "cl_amp": round(cl_amp, 4),
        "st": round(st, 4) if math.isfinite(st) else None,
        "st_crossing": round(st_cross, 4) if math.isfinite(st_cross) else None,
        "steps_per_shedding_period": round(D / (ST_SEED * u_in), 1),
        "benchmark": {
            "ref": {"st": ref_st, "cd": ref_cd, "source": refs["ref"]["source"]},
            "got": {"st": round(st, 4) if math.isfinite(st) else None, "cd": round(cd_mean, 4)},
            "err": {
                "st": round(err_st, 4) if math.isfinite(err_st) else None,
                "cd": round(err_cd, 4),
            },
            "tol": {"st": tol_st, "cd": tol_cd},
            "pass": verdict,
        },
        "finite": True,
        "elapsed_s": round(elapsed, 1),
        "resumed_from": start_step,
    }
    (out_dir / f"result_D{D}.json").write_text(json.dumps(res, indent=2))
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(json.dumps(res), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Square cylinder, Norberg 1993 benchmark, Re=200, blockage 1/20"
    )
    ap.add_argument("--D", type=int, default=20, help="square side in lattice cells")
    ap.add_argument("--domain", default="24x20", help="domain size in diameters LxH")
    ap.add_argument("--u-in", type=float, default=0.1)
    ap.add_argument("--re", type=float, default=200.0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--warmup-frac", type=float, default=0.4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="runs/square_cyl_norberg")
    ap.add_argument("--checkpoint-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    ld, hd = (float(v) for v in args.domain.lower().split("x"))
    run(
        args.D,
        ld,
        hd,
        args.u_in,
        args.re,
        args.steps,
        args.warmup_frac,
        Path(args.out),
        nthreads=args.threads,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
