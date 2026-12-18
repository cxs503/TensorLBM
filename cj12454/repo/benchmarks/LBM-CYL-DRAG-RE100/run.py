#!/usr/bin/env python3
"""LBM-CYL-DRAG-RE100 — flow past a circular cylinder, Re = U*D/nu = 100.

Physics
-------
Two-dimensional incompressible flow past a circular cylinder at Re = 100
(sub-critical vortex street).  The measured quantities are the time-averaged
drag coefficient ``Cd_mean`` and the shedding Strouhal number
``St = f_shed * D / U``.

Reference
---------
Roshko, A. (1954). "An examination of the flow around circular cylinders of
various diameters". J. Fluids Eng. 76(1):37-44.  Re = 100 data point:
``Cd_mean = 1.38``, ``St = 0.164``.  (The same numbers are the
Schaefer-Turek unconfined 2-D cylinder anchor used elsewhere in the repo:
``docs/cylinder_re100_m15432.md``.)

Implementation (library primitives only)
----------------------------------------
``collide_bgk`` / ``collide_mrt``  ->  ``stream``  ->  standard momentum
exchange (:func:`tensorlbm.boundary.boundaries.compute_obstacle_forces`, the
Ladd-1994 form ``F = 2 sum_{x_s} sum_i c_i f_i(x_s)``) -> ``far_field_bc_2d``
(free-stream inlet + lateral faces, zero-gradient outlet, bounce-back on the
cylinder) -> optional downstream viscous sponge
(``make_sponge_strength`` + ``collide_mrt(tau_field=...)``).

Why the standard estimator is primary
--------------------------------------
This runner collides *all* cells (solid included) before streaming, so the
populations at solid nodes are live, evolving populations.  In that scheme
the Ladd sum over all solid nodes is the force the repo's own diagnostics
validate on the free-stream cylinder: it lands within ~13 % of the Roshko
reference already in the transient (1.57 vs 1.38 at Re=100, 1200 steps;
2.37 vs ~2.05 at Re=20, 8000 steps), while the link-restricted "ideal
reversal" form reads 2.55 / 3.28 (the ideal-reversal identity
``f_opp(x_f) = f_q(x_s)`` no longer holds once the solid cells take part in
the collision).  The independent two-population *pair* estimator
(:func:`tensorlbm.momentum_exchange.momentum_exchange_pair_2d`) is recorded
as a cross-check, and the wet-node form is kept as a diagnostic.

Usage
-----
    PYTHONPATH=src python3 benchmarks/LBM-CYL-DRAG-RE100/run.py \
        --case benchmarks/LBM-CYL-DRAG-RE100/case.json \
        --out runs/LBM-CYL-DRAG-RE100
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
    momentum_exchange_wet_node_2d,
)
from tensorlbm.solver import collide_bgk, collide_mrt, stream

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


def _window_from_periods(
    cd: np.ndarray, cl: np.ndarray, steps: int, warmup: int, avg_periods: float
) -> tuple[int, int]:
    """Analysis window = the last ``avg_periods`` shedding periods after warmup."""
    start = warmup
    if avg_periods and avg_periods > 0 and cl.size > warmup + 256:
        st, _ = strouhal_from_lift(cl[warmup:], 1.0, 1.0)  # period in samples
        if math.isfinite(st) and st > 0:
            period = 1.0 / st
            n = int(round(avg_periods * period))
            if n > 0 and steps - n >= warmup:
                start = steps - n
    return int(start), int(steps)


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
    warmup = int(p.get("warmup_steps", int(p.get("warmup_frac", 0.5) * steps)))
    warmup = max(0, min(warmup, steps - 10))
    ld, hd = (float(v) for v in str(p["domain"]).lower().split("x"))
    collision = str(p.get("collision", "BGK")).lower()
    st_seed = float(p.get("seed_st", 0.164))
    seed_ampl = float(p.get("seed_amp", 0.1))
    seed_periods = float(p.get("seed_periods", 2.0))
    sponge_d = float(p.get("sponge_D", 0.0))
    sponge_alpha = float(p.get("sponge_alpha", 10.0))
    cyl_x_D = float(p.get("cyl_x_D", 10.0))
    nthreads = int(p.get("threads", 8))
    avg_periods = float(p.get("avg_periods", 0.0))
    nu = u_in * D / re
    tau = 0.5 + 3.0 * nu

    torch.set_num_threads(nthreads)
    device = torch.device("cpu")
    nx, ny = int(ld * D), int(hd * D)
    x_cyl, y_cyl = cyl_x_D * D, ny / 2.0
    radius = D / 2.0

    mask = circular_mask(nx, ny, x_cyl, y_cyl, radius, device)
    link_index = fluid_solid_link_index_2d(mask)

    tau_field = None
    if sponge_d > 0:
        from tensorlbm.boundaries import make_sponge_strength

        width = int(sponge_d * D)
        sigma = make_sponge_strength(ny, nx, nx - width, width, power=2.0, device=device)
        tau_field = tau * (1.0 + sponge_alpha * sigma)

    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    fx_h: list[float] = []
    fy_h: list[float] = []
    fx_pair: list[float] = []
    fy_pair: list[float] = []
    fx_legacy: list[float] = []
    ckpt_path = out_dir / CKPT_NAME
    if resume and ckpt_path.exists():
        ck = np.load(ckpt_path)
        f = torch.from_numpy(ck["f"].astype(np.float32))
        start_step = int(ck["step"])
        fx_h = [float(v) for v in ck["fx"]]
        fy_h = [float(v) for v in ck["fy"]]
        fx_pair = [float(v) for v in ck["fx_pair"]]
        fy_pair = [float(v) for v in ck["fy_pair"]]
        fx_legacy = [float(v) for v in ck["fx_legacy"]]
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
        if collision == "mrt":
            f = collide_mrt(f, tau, tau_field=tau_field)
        else:
            f = collide_bgk(f, tau)
        f = stream(f)
        # primary: the repository's standard momentum-exchange force (the
        # momentum the fluid hands to the body); cross-check: the independent
        # two-population (momentum-budget) estimator; diagnostic: the
        # "ideal reversal" (wet-node) form, which differs when the solid cells
        # take part in the collision (see docs/m31924/REPORT.md).
        lx, ly = compute_obstacle_forces(f, mask)
        px, py = momentum_exchange_pair_2d(f, mask, link_index=link_index)
        fx, fy = momentum_exchange_wet_node_2d(f, mask, link_index=link_index)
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
        fx_legacy.append(fx)
        if 0 < checkpoint_every and step % checkpoint_every == 0 and step <= steps:
            np.savez_compressed(
                ckpt_path,
                f=f.cpu().numpy(),
                step=step,
                fx=np.asarray(fx_h, dtype=np.float64),
                fy=np.asarray(fy_h, dtype=np.float64),
                fx_pair=np.asarray(fx_pair, dtype=np.float64),
                fy_pair=np.asarray(fy_pair, dtype=np.float64),
                fx_legacy=np.asarray(fx_legacy, dtype=np.float64),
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
    cd_legacy = np.asarray(fx_legacy, dtype=np.float64) / q_dyn
    w0, w1 = _window_from_periods(cd, cl, steps, warmup, avg_periods)

    cd_mean = float(cd[w0:w1].mean())
    cl_mean = float(cl[w0:w1].mean())
    cl_amp = float(np.abs(cl[w0:w1] - cl_mean).max())
    st, st_cross = strouhal_from_lift(cl[w0:w1], D, u_in)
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

    verdict = {
        "Cd_mean": bool(err_cd <= tol),
        "St": bool(abs_err_st <= tol_st_abs) if math.isfinite(abs_err_st) else False,
    }

    np.savez_compressed(
        out_dir / "series.npz",
        cd=cd,
        cl=cl,
        cd_pair=cd_pair,
        cl_pair=cl_pair,
        cd_legacy=cd_legacy,
        analyze_from=w0,
        analyze_to=w1,
        steps=np.arange(1, steps + 1, dtype=np.int64),
    )

    if snapshot:
        rho = f.sum(0)
        ex = torch.tensor([0.0, 1, 0, -1, 0, 1, -1, -1, 1]).view(9, 1, 1)
        ey = torch.tensor([0.0, 0, 1, 0, -1, 1, 1, -1, -1]).view(9, 1, 1)
        ux = ((f * ex).sum(0) / rho).numpy()
        uy = ((f * ey).sum(0) / rho).numpy()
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
            radius=radius,
        )

    res = {
        "case": case["code"],
        "anchor": "BENCH-LBM-CYL-DRAG-RE100",
        "D": D,
        "nx": nx,
        "ny": ny,
        "steps": steps,
        "domain_D": [ld, hd],
        "blockage": D / ny,
        "Re": re,
        "u_in": u_in,
        "nu_lb": nu,
        "tau": round(tau, 6),
        "ma": u_in / math.sqrt(1.0 / 3.0),
        "collision": collision.upper(),
        "lattice": "D2Q9",
        "obstacle": {"type": "circular", "x_cyl": x_cyl, "y_cyl": y_cyl, "radius": radius},
        "sponge": {"D": sponge_d, "alpha": sponge_alpha},
        "seed": {
            "st_seed": st_seed,
            "ampl_frac": seed_ampl,
            "periods": seed_periods,
            "steps": seed_steps,
        },
        "warmup_steps": w0,
        "analyze_to": w1,
        "cd": round(cd_mean, 4),
        "cl_amp": round(cl_amp, 4),
        "cd_estimator": "compute_obstacle_forces (standard momentum exchange)",
        "st": round(st, 4) if math.isfinite(st) else None,
        "st_crossing": round(st_cross, 4) if math.isfinite(st_cross) else None,
        "cd_pair_estimator": round(float(cd_pair[w0:w1].mean()), 4),
        "cd_wet_node_estimator": round(float(cd_legacy[w0:w1].mean()), 4),
        "cd_drift_pct": round(cd_drift, 4) if math.isfinite(cd_drift) else None,
        "benchmark": {
            "ref": {
                "Cd_mean": ref_cd,
                "St": ref_st,
                "source": refs["Cd_mean"]["source"],
            },
            "got": {
                "Cd_mean": round(cd_mean, 4),
                "St": round(st, 4) if math.isfinite(st) else None,
            },
            "err": {
                "Cd_mean": round(err_cd, 4),
                "St": round(err_st, 4) if math.isfinite(err_st) else None,
                "St_abs": round(abs_err_st, 4) if math.isfinite(abs_err_st) else None,
            },
            "tol": {"Cd_mean": tol, "St_abs": tol_st_abs},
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
    ap = argparse.ArgumentParser(description="Circular cylinder, Re=100, D2Q9")
    ap.add_argument("--case", default=str(Path(__file__).resolve().parent / "case.json"))
    ap.add_argument("--out", default="runs/LBM-CYL-DRAG-RE100")
    ap.add_argument("--steps", type=int, default=None, help="override case.json steps")
    ap.add_argument("--domain", default=None, help="override domain LxH in diameters")
    ap.add_argument("--u-in", type=float, default=None, help="override lattice inlet velocity")
    ap.add_argument("--diameter", type=int, default=None, help="override cylinder diameter")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    case = json.loads(Path(args.case).read_text())
    if args.steps is not None:
        case["params"]["steps"] = args.steps
        # keep the warm-up consistent with an overridden (shorter) run
        wu = int(case["params"].get("warmup_steps", 0))
        if wu > args.steps:
            case["params"]["warmup_steps"] = int(0.5 * args.steps)
    if args.domain is not None:
        case["params"]["domain"] = args.domain
    if args.u_in is not None:
        case["params"]["u_in"] = args.u_in
    if args.diameter is not None:
        case["params"]["D"] = args.diameter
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
