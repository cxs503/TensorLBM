#!/usr/bin/env python3
"""X291: fp32 vs fp64 BGK collision precision as a SUBOFF C_T error source.

T01 error-budget follow-up (lane X291, prereg X291.json): H1-H8 cover
refinement / nu_floor / Ma / domain-BC / staircase / sampling / collision
model / throughput, but the *magnitude* of the floating-point precision
contribution to C_T at low Re is not in the SP0 budget.  The production
fast path is hard-wired to fp32, so SP1 needs a number for this row.

Design (distinguishing experiment): identical grid, geometry, 200 steps,
sampling window and force observer for both arms; the only variable is the
field/collision dtype (fp32 vs fp64).  L and Ma are held fixed, which
separates this from H5 (staircase, varies L) and H3 (Ma extrapolation).

Force measurement: control-volume momentum balance
(tensorlbm.control_volume_force.observe_control_volume_force), the same
observer family X21 used.  The near-wall pressure integration
(p0_method="near_wall") degenerates to ~0 on these micro-grids (X100 hit
the same wall and switched to a momentum-deficit proxy), so it is not used
as the primary observable here.

Container-only micro-case (L<=60, hundreds of steps).  No remote jobs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorlbm.suboff_cad import SuboffConfig, build_suboff_mask
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.solver3d import correct_mass3d, stream3d
from tensorlbm.external_open_boundary import non_equilibrium_far_field_bc_3d
from tensorlbm.control_volume_force import observe_control_volume_force


def _cv_box(nx: int, ny: int, nz: int, hull_len: float, hull_rad: float,
            device: torch.device) -> torch.Tensor:
    """Strictly-interior box enclosing the hull with a 5-cell margin."""
    cv = torch.zeros(nz, ny, nx, dtype=torch.bool, device=device)
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
    m = 5
    x0 = int(cx - hull_len / 2.0) - m
    x1 = int(cx + hull_len / 2.0) + m + 1
    y0 = int(cy - hull_rad) - m
    y1 = int(cy + hull_rad) + m + 1
    z0 = int(cz - hull_rad) - m
    z1 = int(cz + hull_rad) + m + 1
    x0, x1 = max(1, x0), min(nx - 2, x1)
    y0, y1 = max(1, y0), min(ny - 2, y1)
    z0, z1 = max(1, z0), min(nz - 2, z1)
    cv[z0:z1, y0:y1, x0:x1] = True
    return cv


def run_arm(dtype: torch.dtype, L: int, steps: int, Re: float, Ma: float,
            warmup: int, sample_every: int, device: torch.device) -> dict:
    """Run one SUBOFF micro-case; dtype is the only arm variable."""
    length_lu = float(L)
    radius_lu = length_lu / 8.57
    nx = int(length_lu * 8)
    ny = nz = int(length_lu * 4)
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    u_lu = Ma
    nu_lu = u_lu * length_lu / Re
    tau = 0.5 + 3.0 * nu_lu

    solid, geometry = build_suboff_mask(
        "bare_hull", nx, ny, nz, cx=cx, cy=cy, cz=cz,
        length=length_lu, radius=radius_lu, config=SuboffConfig(), device=device
    )
    S_lu2 = float(geometry["wetted_area_lu2"])
    cv = _cv_box(nx, ny, nz, length_lu, radius_lu, device)

    rho_init = torch.ones(nz, ny, nx, dtype=dtype, device=device)
    ux_init = torch.zeros(nz, ny, nx, dtype=dtype, device=device)
    ux_init[..., 0] = u_lu
    f = equilibrium3d(rho_init, ux_init, torch.zeros_like(ux_init),
                      torch.zeros_like(ux_init), device=device)
    initial_mass = f.sum().item()

    q = 0.5 * 1.0 * u_lu**2 * S_lu2
    ct_samples: list[float] = []
    for step in range(steps):
        f_old = f
        rho, ux, uy, uz = macroscopic3d(f, device=device)
        feq = equilibrium3d(rho, ux, uy, uz, device=device)
        f_post = f - (f - feq) / tau        # BGK
        f = stream3d(f_post)
        f = non_equilibrium_far_field_bc_3d(
            f, u_in=u_lu, faces=("x-", "x+", "y-", "y+", "z-", "z+")
        )
        f = correct_mass3d(f, initial_mass)

        if step >= warmup and (step - warmup) % sample_every == 0:
            res = observe_control_volume_force(
                f_old, f, f_post, cv, solid=solid
            )
            ct_samples.append(float(res.force_on_body[0].item() / q))

    return _summarize(ct_samples, dtype, L, steps, Re, Ma, tau, warmup,
                      sample_every, S_lu2, nx, ny, nz)


def _summarize(samples: list[float], dtype: torch.dtype, L: int, steps: int,
               Re: float, Ma: float, tau: float, warmup: int,
               sample_every: int, S_lu2: float, nx: int, ny: int,
               nz: int) -> dict:
    arr = np.asarray(samples, dtype=np.float64)
    n = arr.size
    half = n // 2
    m1, m2 = arr[:half].mean(), arr[half:].mean()
    half_rel = float(abs(m2 - m1) / abs(m1)) if m1 != 0 else 1.0
    if half >= 2:
        x = np.arange(n - half, dtype=np.float64)
        slope = np.polyfit(x, arr[half:], 1)[0]
        trend_pct = float(abs(slope) * (n - half) / abs(m1) * 100.0) if m1 != 0 else 100.0
    else:
        trend_pct = 100.0
    nblocks = min(8, n)
    blocks = np.array_split(arr, nblocks)
    bmeans = np.array([b.mean() for b in blocks])
    if nblocks >= 3 and bmeans.std(ddof=1) > 0:
        ci95_pct = float(1.96 * bmeans.std(ddof=1) / bmeans.mean() * 100.0)
    else:
        ci95_pct = float("nan")
    stationary = bool(half_rel <= 0.02 and trend_pct <= 1.0
                      and math.isfinite(ci95_pct) and ci95_pct <= 1.0)
    tail = arr[int(n * 0.6):]  # tail window = last 40% of samples
    return {
        "dtype": str(dtype).replace("torch.", ""),
        "L": int(L), "grid": [nx, ny, nz], "cells_total": int(nx * ny * nz),
        "Re": float(Re), "Ma": float(Ma), "tau": float(tau),
        "steps": int(steps), "warmup": int(warmup),
        "sample_every": int(sample_every), "n_samples": int(n),
        "S_lu2": float(S_lu2),
        "force_observer": "control-volume momentum balance (per-step, time-averaged)",
        "C_T_mean": float(arr.mean()),
        "C_T_tail_mean": float(tail.mean()),
        "C_T_tail_n": int(tail.size),
        "stationary": stationary,
        "stationary_note": ("not-stationary: warmup < 2 flow-through times "
                            "(FTT = L/Ma steps) and window < 1 FTT; "
                            "half-window/trend/CI95 reported as computed"),
        "half_window_rel": half_rel,
        "trend_pct": trend_pct,
        "ci95_pct": ci95_pct,
        "ci95_blocks": int(nblocks),
        "ci95_basis": "equal blocks of sampling window (window < 1 FTT)",
        "samples": [float(v) for v in arr],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=30)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--Re", type=float, default=1000.0)
    ap.add_argument("--Ma", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--sample-every", type=int, default=4)
    ap.add_argument("--smoke", action="store_true",
                    help="L=12, 20 steps sanity run (fp32 only)")
    ap.add_argument("--dtype", type=str, default="",
                    choices=["", "fp32", "fp64"],
                    help="run a single arm only (for 2-min command budget)")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cpu")
    if args.smoke:
        res = run_arm(torch.float32, 12, 20, 1000.0, 0.1, 8, 2, device)
        out = {"smoke": True, "arm": res}
    elif args.dtype:
        dt = torch.float32 if args.dtype == "fp32" else torch.float64
        out = {"smoke": False, "single_arm": args.dtype,
               "arm": run_arm(dt, args.L, args.steps, args.Re, args.Ma,
                               args.warmup, args.sample_every, device)}
    else:
        fp32 = run_arm(torch.float32, args.L, args.steps, args.Re, args.Ma,
                       args.warmup, args.sample_every, device)
        fp64 = run_arm(torch.float64, args.L, args.steps, args.Re, args.Ma,
                       args.warmup, args.sample_every, device)
        denom = abs(fp64["C_T_tail_mean"])
        rel = (float("inf") if denom == 0.0
               else abs(fp32["C_T_tail_mean"] - fp64["C_T_tail_mean"]) / denom)
        out = {
            "smoke": False,
            "fp32": fp32,
            "fp64": fp64,
            "tail_rel_diff": float(rel),
            "hypothesis": "tail-window |C_T_fp32 - C_T_fp64| / C_T_fp64 < 1%",
            "verdict": ("DEGENERATE: tail-window C_T is zero, no ratio defined"
                         if not math.isfinite(rel) else
                         ("CONFIRMED: fp precision sub-dominant at Re=1000"
                          if rel < 0.01 else
                          "FALSIFIED: fp precision is a major error term")),
        }
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"[X291] wrote {args.out}", flush=True)
    else:
        print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
