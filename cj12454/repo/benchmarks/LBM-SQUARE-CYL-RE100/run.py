#!/usr/bin/env python3
"""LBM-SQUARE-CYL-RE100 — flow past a square cylinder, Re = U*D/nu = 100, blockage D/H = 1/40.

Physics
-------
Two-dimensional incompressible flow past a square cylinder at Re=100.
D2Q9 lattice, BGK collision, half-way bounce-back on cylinder surface,
Dirichlet inlet, zero-gradient outlet, bounce-back lateral walls.

References
----------
Norberg, C. (2003). "Fluctuating lift on a square cylinder: experimental results".
  Table 1, Re=100, blockage 2.5%: Cd_mean = 1.48.
  Fig. 4, Re=100: St = 0.135.

Implementation
--------------
Reuses TensorLBM's D2Q9 BGK kernel and momentum-exchange force calculation.
Grid resolution: D=4 lu, domain=40Dx40D (160x160 lu).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tensorlbm.boundaries import compute_obstacle_forces, far_field_bc_2d
from tensorlbm.d2q9 import equilibrium
from tensorlbm.solver import collide_bgk, stream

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


def pipeline_step(f: torch.Tensor, tau: float, u_in: float, mask: torch.Tensor):
    """One LBM step: BGK collide + stream + momentum-exchange force + far-field BC.

    Every operator here uses the top-level D2Q9 lattice (``tensorlbm.d2q9.C``),
    so the collision, streaming, force, and boundary steps are mutually
    consistent.  The pre-fix version paired ``collide_bgk2d`` -- which uses the
    *different* ``tensorlbm.boundary.d2q9.C2Q9`` index ordering (2<->3 and 7<->8
    swapped) -- with the top-level ``stream``/``far_field_bc_2d``/
    ``compute_obstacle_forces``; the collision then read the populations in the
    wrong ordering and scrambled the velocity field every step (Cd ~ 38 instead
    of ~ 1.5).  ``collide_bgk2d`` itself is left untouched because its other
    callers (e.g. the ASBL verification) are self-consistent in the C2Q9 order.
    """
    f = collide_bgk(f, tau)
    f = stream(f)
    fx, fy = compute_obstacle_forces(f, mask)  # post-stream, pre-bounce-back
    f = far_field_bc_2d(f, u_in, mask)
    return f, fx, fy


def run(
    case: dict,
    out_dir: Path,
    snapshot: bool = True,
    checkpoint_every: int = 2000,
    resume: bool = False,
):
    p = case["params"]
    D = int(p["D"])
    re = float(p["Re"])
    u_in = float(p["u_in"])
    steps = int(p["steps"])
    warmup_frac = float(p["warmup_frac"])
    ld, hd = (float(v) for v in str(p["domain"]).lower().split("x"))
    st_seed = float(p.get("seed_st", 0.16))
    seed_ampl = float(p.get("seed_amp", 0.1))
    seed_periods = float(p.get("seed_periods", 2.0))
    cyl_x_D = float(p.get("cyl_x_D", 8.0))
    nthreads = int(p.get("threads", 8))

    torch.set_num_threads(nthreads)
    device = torch.device("cpu")
    nx, ny = int(ld * D), int(hd * D)
    nu = u_in * D / re
    tau = 0.5 + 3.0 * nu
    x_cyl, y_cyl = cyl_x_D * D, ny / 2.0

    # square obstacle, side D, centred at (x_cyl, y_cyl)
    x0, y0 = int(x_cyl - D / 2.0), int(y_cyl - D / 2.0)
    mask = square_mask(nx, ny, x0, y0, D, device)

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

    omega_seed = 2.0 * math.pi * st_seed * u_in / D
    seed_steps = int(round(seed_periods * D / (st_seed * u_in)))
    uy_amp = seed_ampl * u_in

    t0 = time.time()
    for step in range(start_step + 1, steps + 1):
        f, fx, fy = pipeline_step(f, tau, u_in, mask)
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
        if 0 < checkpoint_every and step % checkpoint_every == 0 and step <= steps:
            np.savez_compressed(
                ckpt_path,
                f=f.cpu().numpy(),
                step=step,
                fx=np.asarray(fx_hist, dtype=np.float64),
                fy=np.asarray(fy_hist, dtype=np.float64),
            )
        if step % 2000 == 0:
            rate = (step - start_step) / max(time.time() - t0, 1e-9)
            eta = (steps - step) / max(rate, 1e-9)
            print(f"[step {step}/{steps}] {rate:.1f} steps/s, ETA {eta / 60:.1f} min", flush=True)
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

    # reference comparison (scored refs only)
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    tol = float(case["tolerance"]["rel_tol"])
    ref_cd = float(refs["Cd_mean"]["value"])
    ref_st = float(refs["St"]["value"])
    err_cd = abs(cd_mean - ref_cd) / ref_cd
    err_st = abs(st - ref_st) / ref_st if math.isfinite(st) else float("nan")
    verdict = {
        "cd": bool(err_cd <= tol),
        "st": bool(err_st <= tol) if math.isfinite(err_st) else False,
    }

    np.savez_compressed(
        out_dir / "series.npz",
        cd=cd_series,
        cl=cl_series,
        analyze_from=w0,
        steps=np.arange(1, steps + 1, dtype=np.int64),
    )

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
            out_dir / "field.npz",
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
        "case": case["code"],
        "anchor": "BENCH-LBM-SQUARE-CYL-RE100",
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
        "collision": p.get("collision", "BGK"),
        "lattice": p.get("lattice", "D2Q9"),
        "obstacle": {"type": "square", "x0": x0, "y0": y0, "side": D},
        "seed": {
            "st_seed": st_seed,
            "ampl_frac": seed_ampl,
            "periods": seed_periods,
            "steps": seed_steps,
        },
        "warmup_frac": warmup_frac,
        "analyze_from": w0,
        "cd": round(cd_mean, 4),
        "cl_amp": round(cl_amp, 4),
        "st": round(st, 4) if math.isfinite(st) else None,
        "st_crossing": round(st_cross, 4) if math.isfinite(st_cross) else None,
        "benchmark": {
            "ref": {
                "cd": ref_cd,
                "st": ref_st,
                "source": refs["Cd_mean"]["source"],
            },
            "got": {
                "cd": round(cd_mean, 4),
                "st": round(st, 4) if math.isfinite(st) else None,
            },
            "err": {
                "cd": round(err_cd, 4),
                "st": round(err_st, 4) if math.isfinite(err_st) else None,
            },
            "tol": {"cd": tol, "st": tol},
            "pass": verdict,
        },
        "finite": True,
        "elapsed_s": round(elapsed, 1),
        "resumed_from": start_step,
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(json.dumps(res), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Square cylinder, Re=100, BGK, blockage 1/40")
    ap.add_argument("--case", default=str(Path(__file__).resolve().parent / "case.json"))
    ap.add_argument("--out", default="runs/LBM-SQUARE-CYL-RE100")
    ap.add_argument("--steps", type=int, default=None, help="override case.json steps (smoke test)")
    ap.add_argument("--domain", default=None, help="override domain LxH in diameters (smoke test)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    case = json.loads(Path(args.case).read_text())
    if args.steps is not None:
        case["params"]["steps"] = args.steps
    if args.domain is not None:
        case["params"]["domain"] = args.domain
    if args.threads is not None:
        case["params"]["threads"] = args.threads
    run(
        case,
        Path(args.out),
        snapshot=not args.no_snapshot,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
