#!/usr/bin/env python3
"""LBM-KARMAN-CYL-RE100 — 2D circular-cylinder Karman vortex street at Re=100.

Physics
-------
Two-dimensional incompressible flow past a circular cylinder at Re = 100
(sub-critical vortex street).  Measured quantities: the time-averaged drag
coefficient ``Cd_mean`` and the shedding Strouhal number
``St = f_shed * D / U``.

Reference
---------
Williamson, C. H. K. (1996). "Vortex dynamics in the cylinder wake".
Annu. Rev. Fluid Mech. 28:477-539.  Re=100 data point: ``St = 0.164``
(Fig. 4), ``Cd_mean`` in [1.3, 1.5] (Sec. 3, representative 1.38).
The same anchor (St=0.164, Cd=1.383796) is the Schäfer-Turek / Roshko
unconfined 2-D cylinder value used elsewhere in the repo
(``benchmarks/LBM-CYL-DRAG-RE100``).

Implementation (library primitives only)
----------------------------------------
``collide_bgk`` -> ``stream`` -> standard momentum exchange
(:func:`tensorlbm.boundary.boundaries.compute_obstacle_forces`, the
Ladd-1994 form ``F = 2 sum_{x_s} sum_i c_i f_i(x_s)``) + the independent
two-population *pair* estimator
(:func:`tensorlbm.momentum_exchange.momentum_exchange_pair_2d`, the
per-link momentum ledger) -> ``far_field_bc_2d`` (free-stream inlet +
lateral faces, zero-gradient outlet, bounce-back on the cylinder).
A short sinusoidal inlet perturbation (``seed_st``) accelerates the
onset of vortex shedding; the analysis window discards the first
``warmup_steps`` (transient).

Usage
-----
    PYTHONPATH=src python3 benchmarks/LBM-KARMAN-CYL-RE100/run.py \
        --D 40 --steps 20000 --out runs/karman_re100_D40
    PYTHONPATH=src python3 benchmarks/LBM-KARMAN-CYL-RE100/run.py \
        --D 60 --steps 40000 --out runs/karman_re100_D60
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
from tensorlbm.momentum_exchange import (
    fluid_solid_link_index_2d,
    momentum_exchange_pair_2d,
)
from tensorlbm.solver import collide_bgk, stream

CKPT_NAME = "checkpoint.npz"


def circular_mask(
    nx: int, ny: int, x_cyl: float, y_cyl: float, radius: float, device: torch.device
) -> torch.Tensor:
    """Boolean mask of a circular obstacle (cell centres inside the radius)."""
    xx = torch.arange(nx, device=device).view(1, -1).float()
    yy = torch.arange(ny, device=device).view(-1, 1).float()
    return (xx - x_cyl) ** 2 + (yy - y_cyl) ** 2 <= radius**2


def strouhal_from_lift(lift: np.ndarray, diameter: float, u_inf: float):
    """Spectral Strouhal number (Hann window + parabolic peak) and a zero-crossing check."""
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
    st = float((k + delta) / signal.size * diameter / u_inf)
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
    case: dict,
    out_dir: Path,
    D: int | None = None,
    steps: int | None = None,
    snapshot: bool = True,
    checkpoint_every: int = 2000,
    resume: bool = False,
):
    p = case["params"]
    D = int(D if D is not None else p["D"])
    re = float(p["Re"])
    u_in = float(p["u_in"])
    steps = int(steps if steps is not None else p["steps"])
    warmup = int(p.get("warmup_steps", 5000))
    warmup = max(0, min(warmup, steps - 10))
    ld, hd = (float(v) for v in str(p["domain"]).lower().split("x"))
    st_seed = float(p.get("seed_st", 0.164))
    seed_ampl = float(p.get("seed_amp", 0.1))
    seed_periods = float(p.get("seed_periods", 1.0))
    cyl_x_D = float(p.get("cyl_x_D", 5.0))
    nthreads = int(p.get("threads", 16))
    nu = u_in * D / re
    tau = 0.5 + 3.0 * nu

    torch.set_num_threads(nthreads)
    device = torch.device("cpu")
    nx, ny = int(ld * D), int(hd * D)
    x_cyl, y_cyl = cyl_x_D * D, ny / 2.0
    radius = D / 2.0

    mask = circular_mask(nx, ny, x_cyl, y_cyl, radius, device)
    link_index = fluid_solid_link_index_2d(mask)

    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    fx_h: list[float] = []
    fy_h: list[float] = []
    fx_pair: list[float] = []
    fy_pair: list[float] = []
    ckpt_path = out_dir / CKPT_NAME
    if resume and ckpt_path.exists():
        ck = np.load(ckpt_path)
        f = torch.from_numpy(ck["f"].astype(np.float32))
        start_step = int(ck["step"])
        fx_h = [float(v) for v in ck["fx"]]
        fy_h = [float(v) for v in ck["fy"]]
        fx_pair = [float(v) for v in ck["fx_pair"]]
        fy_pair = [float(v) for v in ck["fy_pair"]]
        print(f"[resume] from step {start_step} ({len(fx_h)} force samples)", flush=True)
    else:
        rho0 = torch.ones((ny, nx), device=device)
        f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
        # body cells start at rest equilibrium: with a free-stream equilibrium
        # inside the body the first bounce-back would inject a fictitious
        # "starting impulse" (the wet-node estimator would read a non-zero
        # drag at t = 0 instead of exactly zero).
        f_rest = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))
        f = torch.where(mask.unsqueeze(0), f_rest, f)

    omega_seed = 2.0 * math.pi * st_seed * u_in / D
    seed_steps = int(round(seed_periods * D / (st_seed * u_in)))
    uy_amp = seed_ampl * u_in

    t0 = time.time()
    for step in range(start_step + 1, steps + 1):
        f = collide_bgk(f, tau)
        f = stream(f)
        # primary: the repository's standard momentum-exchange force (the
        # momentum the fluid hands to the body); cross-check: the independent
        # two-population (per-link momentum-budget) estimator.
        lx, ly = compute_obstacle_forces(f, mask)
        px, py = momentum_exchange_pair_2d(f, mask, link_index=link_index)
        f = far_field_bc_2d(f, u_in, mask)
        if step <= seed_steps:
            uy_val = uy_amp * math.sin(omega_seed * step)
            uy_col = torch.full((ny, 1), uy_val, device=device, dtype=f.dtype)
            f[:, :, 0] = equilibrium(
                torch.ones((ny, 1), device=device, dtype=f.dtype),
                torch.full((ny, 1), u_in, device=device, dtype=f.dtype),
                uy_col,
            )[:, :, 0]
        fx_h.append(float(lx.item()))
        fy_h.append(float(ly.item()))
        fx_pair.append(px)
        fy_pair.append(py)
        if 0 < checkpoint_every and step % checkpoint_every == 0 and step <= steps:
            np.savez_compressed(
                ckpt_path,
                f=f.cpu().numpy(),
                step=step,
                fx=np.asarray(fx_h, dtype=np.float64),
                fy=np.asarray(fy_h, dtype=np.float64),
                fx_pair=np.asarray(fx_pair, dtype=np.float64),
                fy_pair=np.asarray(fy_pair, dtype=np.float64),
            )
        if step % 2000 == 0:
            rate = (step - start_step) / max(time.time() - t0, 1e-9)
            eta = (steps - step) / max(rate, 1e-9)
            print(f"[step {step}/{steps}] {rate:.1f} steps/s, ETA {eta / 60:.1f} min", flush=True)
        if step % 1000 == 0 and not bool(torch.isfinite(f).all().item()):
            raise RuntimeError(f"non-finite populations at step {step} (D={D})")
    elapsed = time.time() - t0
    if not bool(torch.isfinite(f).all().item()):
        raise RuntimeError(f"D={D}: non-finite populations after {steps} steps")

    q_dyn = 0.5 * u_in * u_in * D  # rho = 1, D in lattice units
    cd = np.asarray(fx_h, dtype=np.float64) / q_dyn
    cl = np.asarray(fy_h, dtype=np.float64) / q_dyn
    cd_pair = np.asarray(fx_pair, dtype=np.float64) / q_dyn
    cl_pair = np.asarray(fy_pair, dtype=np.float64) / q_dyn
    w0, w1 = warmup, steps

    cd_mean = float(cd[w0:w1].mean())
    cl_mean = float(cl[w0:w1].mean())
    cl_amp = float(np.abs(cl[w0:w1] - cl_mean).max())
    st, st_cross = strouhal_from_lift(cl[w0:w1], D, u_in)
    cd_pair_mean = float(cd_pair[w0:w1].mean())
    st_pair, st_pair_cross = strouhal_from_lift(cl_pair[w0:w1], D, u_in)
    half = w0 + (w1 - w0) // 2
    cd_drift = (
        100.0 * abs(cd[half:w1].mean() - cd[w0:half].mean()) / abs(cd_mean)
        if w1 - w0 > 10
        else float("nan")
    )

    # reference comparison (scored refs only)
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    tol = float(case["tolerance"]["rel_tol"])
    extra_tol = case["tolerance"].get("extra", {})
    ref_cd = float(refs["Cd_mean"]["value"])
    ref_st = float(refs["St"]["value"])
    err_cd = abs(cd_mean - ref_cd) / ref_cd
    err_st = abs(st - ref_st) / ref_st if math.isfinite(st) else float("nan")
    abs_err_st = abs(st - ref_st) if math.isfinite(st) else float("nan")
    tol_st_abs = float(extra_tol.get("St_abs_tol", tol * ref_st))
    tol_cd = float(extra_tol.get("Cd_rel_tol", tol))

    verdict = {
        "St": bool(abs_err_st <= tol_st_abs) if math.isfinite(abs_err_st) else False,
        "Cd_mean": bool(err_cd <= tol_cd),
    }

    np.savez_compressed(
        out_dir / "series.npz",
        cd=cd,
        cl=cl,
        cd_pair=cd_pair,
        cl_pair=cl_pair,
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
        )

    res = {
        "case": case["code"],
        "anchor": "BENCH-LBM-KARMAN-CYL-RE100",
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
        "obstacle": {"type": "circle", "x_cyl": x_cyl, "y_cyl": y_cyl, "D": D},
        "seed": {
            "st_seed": st_seed,
            "ampl_frac": seed_ampl,
            "periods": seed_periods,
            "steps": seed_steps,
        },
        "warmup_steps": warmup,
        "analyze_from": w0,
        "cd": round(cd_mean, 4),
        "cd_pair": round(cd_pair_mean, 4),
        "cl_amp": round(cl_amp, 4),
        "st": round(st, 4) if math.isfinite(st) else None,
        "st_crossing": round(st_cross, 4) if math.isfinite(st_cross) else None,
        "st_pair": round(st_pair, 4) if math.isfinite(st_pair) else None,
        "cd_drift_pct": round(cd_drift, 3) if math.isfinite(cd_drift) else None,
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
            "tol": {"cd": tol_cd, "st": tol_st_abs},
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
    ap = argparse.ArgumentParser(description="Circular cylinder Karman street, Re=100, BGK")
    ap.add_argument("--case", default=str(Path(__file__).resolve().parent / "case.json"))
    ap.add_argument("--out", default="runs/LBM-KARMAN-CYL-RE100")
    ap.add_argument("--D", type=int, default=None, help="override case.json D (smoke test)")
    ap.add_argument("--steps", type=int, default=None, help="override case.json steps (smoke test)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    case = json.loads(Path(args.case).read_text())
    if args.threads is not None:
        case["params"]["threads"] = args.threads
    run(
        case,
        Path(args.out),
        D=args.D,
        steps=args.steps,
        snapshot=not args.no_snapshot,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
