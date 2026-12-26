#!/usr/bin/env python3
"""LBM-SQUARE-CYL-RE100-NORBERG — flow past a square cylinder, Re = U*D/nu = 100, blockage D/H = 1/40.

Reference: Norberg (1993), J. Wind Eng. Ind. Aerodyn. 49:187-196,
DOI:10.1016/0167-6105(93)90014-f (square-cylinder experimental benchmark,
Table 2, Re=100: Cd ~ 1.48, St ~ 0.125); cross-check Okajima (1982),
J. Fluid Mech. 132:209-227, Fig. 8/9 (Cd ~ 1.488, St ~ 0.125).

Same repository-verified solver chain as ``benchmarks/case_pool/square_cyl_norberg``
(library primitives only, zero hand-written collide/stream/equilibrium):

    collide_mrt(tau_field)  ->  stream  ->  compute_obstacle_forces (Ladd MEM)
    ->  far_field_bc_2d(inlet/lateral Dirichlet, zero-gradient outlet,
       obstacle half-way bounce-back)

with a downstream viscous sponge ``tau_field = tau*(1 + alpha*sigma)``
(``make_sponge_strength``) and a two-period transverse-velocity seeding at the
inlet so shedding starts deterministically instead of from round-off.

Reduction (identical estimator to the verified Re=200 case):
  * Cd = mean(Fx) / (0.5 * rho * u_in^2 * D) over the analysis window,
  * St = spectral peak of the lift signal (Hann window + parabolic peak
    interpolation), cross-checked by hysteretic zero crossings.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/run.py \
        --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/case.json \
        --out runs/LBM-SQUARE-CYL-RE100-NORBERG
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import time
from datetime import datetime, timezone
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

CKPT_NAME = "checkpoint.npz"


def _sha256(path: Path) -> str | None:
    """Digest of an artifact file (tamper-evidence for the verdict chain)."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def square_mask(
    nx: int, ny: int, x0: int, y0: int, side: int, device: torch.device
) -> torch.Tensor:
    """Boolean mask for a square obstacle with corners (x0, y0) and (x0+side, y0+side)."""
    xx = torch.arange(nx, device=device).view(1, -1)
    yy = torch.arange(ny, device=device).view(-1, 1)
    return (xx >= x0) & (xx < x0 + side) & (yy >= y0) & (yy < y0 + side)


def strouhal_from_lift(lift: np.ndarray, dt: float, diameter: float, u_inf: float):
    """Spectral Strouhal number (Hann window + parabolic peak) and zero-crossing check.

    ``dt`` is the sampling interval of ``lift`` expressed in the *same* time
    units as ``diameter / u_inf`` (lattice units -> ``dt = 1``).  The shedding
    frequency in cycles per unit time is ``f = (k + delta) / (N * dt)`` and
    ``St = f * D / U``; the crossing cross-check uses the period
    ``median(diff(cross)) * dt``.  (Regression: ``tests/test_square_cyl_norberg_strouhal_dt.py``.)
    """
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
    f_peak = (k + delta) / (signal.size * dt)  # cycles per unit time
    st = float(f_peak * diameter / u_inf)
    # hysteretic crossings for an independent period estimate
    thr = 0.25 * float(np.abs(signal).max())
    sig = np.where(signal >= thr, 1, np.where(signal <= -thr, -1, 0))
    idx = np.where(sig != 0, np.arange(sig.size), -1)
    last = np.maximum.accumulate(idx)
    state = np.where(last >= 0, sig[np.maximum(last, 0)], 0)
    cross = np.where((state[:-1] < 0) & (state[1:] > 0))[0] + 1
    st_cross = float("nan")
    if len(cross) >= 3:
        period = float(np.median(np.diff(cross))) * dt  # samples -> time units
        st_cross = float(diameter / (u_inf * period))
    return st, st_cross


def run(
    case: dict,
    out_dir: Path,
    snapshot: bool = True,
    checkpoint_every: int = 2000,
    resume: bool = False,
    device_name: str = "cpu",
):
    p = case["params"]
    D = int(p["D"])
    re = float(p["Re"])
    u_in = float(p["u_in"])
    steps = int(p["steps"])
    warmup_frac = float(p["warmup_frac"])
    ld, hd = (float(v) for v in str(p["domain"]).lower().split("x"))
    st_seed = float(p["seed_st"])
    seed_ampl = float(p["seed_amp"])
    seed_periods = float(p["seed_periods"])
    sponge_d = float(p.get("sponge_D", 10.0))
    sponge_alpha = float(p.get("sponge_alpha", 10.0))
    sponge_power = float(p.get("sponge_power", 2.0))
    cyl_x_D = float(p.get("cyl_x_D", 8.0))
    nthreads = int(p.get("threads", 8))

    torch.set_num_threads(nthreads)
    device = torch.device(device_name)
    nx, ny = int(ld * D), int(hd * D)
    nu = u_in * D / re
    tau = 0.5 + 3.0 * nu
    x_cyl, y_cyl = cyl_x_D * D, ny / 2.0

    # square obstacle, side D, centred at (x_cyl, y_cyl)
    x0, y0 = int(x_cyl - D / 2.0), int(y_cyl - D / 2.0)
    mask = square_mask(nx, ny, x0, y0, D, device)

    sigma = make_sponge_strength(
        ny,
        nx,
        int(nx - sponge_d * D),
        int(sponge_d * D),
        power=sponge_power,
        device=device,
    )
    tau_field = tau * (1.0 + sponge_alpha * sigma)

    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    fx_hist: list[float] = []
    fy_hist: list[float] = []
    ckpt_path = out_dir / CKPT_NAME
    if resume and ckpt_path.exists():
        ck = np.load(ckpt_path)
        f = torch.from_numpy(ck["f"].astype(np.float32)).to(device)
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
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
        fx_hist.append(float(fx))
        fy_hist.append(float(fy))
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
    cd_std = float(cd_series[w0:].std())
    cl_amp = float(np.abs(cl_series[w0:] - cl_series[w0:].mean()).max())
    st, st_cross = strouhal_from_lift(cl_series[w0:], 1.0, D, u_in)
    # shedding periods contained in the analysis window (dt = 1 lattice step)
    n_periods = float((steps - w0) * st * u_in / D) if math.isfinite(st) else float("nan")

    # reference comparison (scored refs only)
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    tol = float(case["tolerance"]["rel_tol"])
    ref_cd = float(refs["Cd"]["value"])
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
        "anchor": case.get("anchor", "BENCH-LBM-SQUARE-CYL-RE100-NORBERG"),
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
        "collision": p.get("collision", "MRT"),
        "lattice": p.get("lattice", "D2Q9"),
        "obstacle": {"type": "square", "x0": x0, "y0": y0, "side": D},
        "sponge": {
            "x0": int(nx - sponge_d * D),
            "width": int(sponge_d * D),
            "alpha": sponge_alpha,
            "power": sponge_power,
        },
        "seed": {
            "st_seed": st_seed,
            "ampl_frac": seed_ampl,
            "periods": seed_periods,
            "steps": seed_steps,
        },
        "warmup_frac": warmup_frac,
        "analyze_from": w0,
        "cd": round(cd_mean, 4),
        "cd_std": round(cd_std, 4),
        "cl_amp": round(cl_amp, 4),
        "n_shedding_periods_in_window": round(n_periods, 2) if math.isfinite(n_periods) else None,
        "st": round(st, 4) if math.isfinite(st) else None,
        "st_crossing": round(st_cross, 4) if math.isfinite(st_cross) else None,
        "benchmark": {
            "ref": {
                "cd": ref_cd,
                "st": ref_st,
                "source": refs["Cd"]["source"],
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
        "provenance": {
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "cwd": str(Path.cwd()),
            "device": device_name,
            "threads": nthreads,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": os.sys.version.split()[0],
            "run_py_sha256": _sha256(Path(__file__).resolve()),
            "series_sha256": _sha256(out_dir / "series.npz"),
            "field_sha256": _sha256(out_dir / "field.npz") if snapshot else None,
        },
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(json.dumps(res), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Square cylinder, Norberg 1993 benchmark, Re=100, blockage 1/40"
    )
    ap.add_argument("--case", default=str(Path(__file__).resolve().parent / "case.json"))
    ap.add_argument("--out", default="runs/LBM-SQUARE-CYL-RE100-NORBERG")
    ap.add_argument("--steps", type=int, default=None, help="override case.json steps (smoke test)")
    ap.add_argument("--domain", default=None, help="override domain LxH in diameters (smoke test)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument(
        "--device",
        default="cpu",
        help="torch device for the LBM kernel (cpu | cuda); results are float32 either way",
    )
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
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
