"""X330 (T01 error-budget follow-up): mechanism decomposition of the production soft-chain vs
hard-mask-chain C_D gap at container scale.

Arm A (soft, production chain): ``differentiable_step(..., soft=SuboffAdGeometry)`` — soft
bounce-back ``w p + (1-w) p[opp]`` + NoDynamics mix ``w f_col + (1-w) f`` + equilibrium inlet +
copy outlet + free-slip walls + probe; force with the soft solid weight ``1 - w``.
Arm B (hard, same voxel hull): ``differentiable_step(..., mask=geom.hard_mask())`` — hard
bounce-back, no mix; force with the boolean hard mask.  Same initial field / tau / u_in / BC.

A-priori geometric ratio (zero dynamics): soft solid volume ``(1-w).sum()`` vs hard solid volume
``hard_mask.sum()`` (displacement proxy), plus interface cell counts.

Decomposition: ``residual = 1 - vol_ratio / cd_ratio``.  ``|residual| < 0.5`` -> size/area
dominated; ``>= 0.5`` -> wall-dynamics (slip / mix) dominated.  Sign: residual < 0 means the soft
wall is slipperier than the size ratio predicts (slip cancels part of the size effect); residual >
0 means the mix / soft treatment adds drag beyond the size effect.

Forward-only (``torch.no_grad``), manual step loop, per-step Ladd force history.  Container
micro-smoke scale (L<=60).  No site information.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensorlbm.autograd_path import differentiable_step, obstacle_force  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
)
from tensorlbm.suboff_fast_cpu import SuboffGrid  # noqa: E402


def _build(L: float, re: float, u_in: float, epsilon: float, dtype: str):
    cfg = SuboffAdConfig(
        L=float(L),
        n_steps=1,
        re=float(re),
        u_in=float(u_in),
        rho0=1.0,
        epsilon=float(epsilon),
        probe_start=0,
        init="rest",
        solver="eager",
        weight_mode="sdf",
        checkpoint=False,
        wall_method="free-slip",
        device="cpu",
        dtype=dtype,
    )
    grid = cfg.grid
    geom = SuboffAdGeometry(grid, None, epsilon=float(epsilon), device="cpu", dtype=getattr(torch, dtype))
    return cfg, grid, geom


def _geometry_ratios(geom: SuboffAdGeometry, grid: SuboffGrid, dtype: str) -> dict:
    dt = getattr(torch, dtype)
    with torch.no_grad():
        w = geom.fluid_weight(grid.nz, grid.ny, grid.nx, dtype=dt).detach()
        hard = geom.hard_mask().to(dtype=dt)
        v_soft = float((1.0 - w).sum().item())
        v_hard = float(hard.sum().item())
        band = ((w > 0.0) & (w < 1.0)).sum().item()
        # interface cell counts (6-connectivity): solid/band cell with >=1 fluid neighbour
        def _iface(solid: torch.Tensor) -> int:
            fluid = 1.0 - solid
            n = torch.zeros_like(fluid)
            for sh in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                n += torch.roll(fluid, shifts=sh, dims=(0, 1, 2))
            return int(((solid > 0.5) & (n > 0.0)).sum().item())
        a_hard = _iface(hard)
        a_soft = _iface(1.0 - w)
    return {
        "L": float(grid.L),
        "nx": int(grid.nx),
        "ny": int(grid.ny),
        "nz": int(grid.nz),
        "cells_total": int(grid.nx * grid.ny * grid.nz),
        "epsilon": float(geom.epsilon),
        "v_soft_cells": v_soft,
        "v_hard_cells": v_hard,
        "vol_ratio_soft_over_hard": v_soft / v_hard if v_hard > 0 else None,
        "band_cells": int(band),
        "iface_hard_cells": a_hard,
        "iface_soft_cells": a_soft,
        "iface_ratio_soft_over_hard": (a_soft / a_hard) if a_hard > 0 else None,
        "area_convention": (
            "vol_ratio = sum(1-w)/sum(hard_mask) (soft solid volume vs hard solid volume, "
            "cell units; displacement proxy). iface_* = 6-connectivity solid/band cells with "
            ">=1 fluid neighbour (interface cell count)."
        ),
    }


def _run_arm(
    arm: str,
    cfg: SuboffAdConfig,
    geom: SuboffAdGeometry,
    grid: SuboffGrid,
    n_steps: int,
    dtype: str,
    ckpt_dir: str | None = None,
    resume_from: int = 0,
) -> dict:
    dt = getattr(torch, dtype)
    inlet, outlet, walls = cfg.specs
    tau = float(cfg.tau)
    with torch.no_grad():
        w = geom.fluid_weight(grid.nz, grid.ny, grid.nx, dtype=dt).detach()
        f0 = None
        if arm == "soft":
            solid = 1.0 - w
            soft, mask = geom, None
        else:
            hard = geom.hard_mask().to(dtype=dt)
            solid = hard
            soft, mask = None, hard.bool()
        hist: list[float] = []
        t0 = time.perf_counter()
        start = resume_from
        if ckpt_dir and resume_from > 0:
            ck = os.path.join(ckpt_dir, f"{arm}_step{resume_from}.pt")
            blob = torch.load(ck, map_location="cpu")
            f = blob["f"]
            hist = list(blob["hist"])
        else:
            f = initial_field(w, cfg)
        every = 50 if ckpt_dir else 0
        for t in range(start, n_steps):
            f, f_probe = differentiable_step(
                f, tau, mask, soft=soft, return_probe=True,
                inlet=inlet, outlet=outlet, walls=walls,
            )
            fx = obstacle_force(f_probe, solid)[0]
            hist.append(float(fx.item()))
            if every and ((t + 1) % every == 0 or (t + 1) == n_steps):
                torch.save({"f": f.detach(), "hist": hist}, os.path.join(ckpt_dir, f"{arm}_step{t + 1}.pt"))
        wall_s = time.perf_counter() - t0
    s_per_step = wall_s / max(1, (n_steps - start))
    return {"arm": arm, "n_steps": n_steps, "force_fx": hist, "wall_s": wall_s, "s_per_step": s_per_step, "tau": tau}


def _tail_stats(hist: list[float], frac: float = 0.5) -> dict:
    n = len(hist)
    k = max(1, int(round(n * frac)))
    tail = hist[n - k:]
    mean = sum(tail) / len(tail)
    # stationarity triple (protocol §4) on the tail: half-diff, slope, CI95 (>=8 blocks)
    half = max(1, len(tail) // 2)
    h1 = sum(tail[:half]) / half
    h2 = sum(tail[half:]) / (len(tail) - half)
    half_diff_pct = abs(h2 - h1) / abs(h1) * 100.0 if h1 != 0 else None
    xs = list(range(len(tail)))
    xm = sum(xs) / len(xs)
    ym = sum(tail) / len(tail)
    sxx = sum((x - xm) ** 2 for x in xs)
    slope = (sum((x - xm) * (y - ym) for x, y in zip(xs, tail)) / sxx) if sxx > 0 else 0.0
    slope_pct = abs(slope) * len(tail) / abs(ym) * 100.0 if ym != 0 else None
    nblk = 8
    ci95_pct = None
    if len(tail) >= nblk * 2:
        blk = len(tail) // nblk
        means = [sum(tail[i * blk:(i + 1) * blk]) / blk for i in range(nblk)]
        bm = sum(means) / nblk
        var = sum((m - bm) ** 2 for m in means) / (nblk - 1)
        se = math.sqrt(var / nblk)
        ci95_pct = 1.96 * se / abs(bm) * 100.0 if bm != 0 else None
    stationary = (
        half_diff_pct is not None and slope_pct is not None and ci95_pct is not None
        and half_diff_pct <= 2.0 and slope_pct <= 1.0 and ci95_pct <= 1.0
    )
    return {
        "tail_frac": frac,
        "tail_len": len(tail),
        "tail_mean_fx": mean,
        "half_diff_pct": half_diff_pct,
        "slope_pct": slope_pct,
        "ci95_pct": ci95_pct,
        "stationary": bool(stationary),
        "stationary_label": "stationary" if stationary else "未定常",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, default=20.0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--re", type=float, default=1000.0)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--epsilon", type=float, default=0.5)
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--arm", choices=["soft", "hard", "both"], default="both")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--resume-from", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="run 20 steps, print s/step only")
    ap.add_argument("--geometry-only", action="store_true", help="compute a-priori geometry ratios only, no dynamics")
    args = ap.parse_args()

    cfg, grid, geom = _build(args.L, args.re, args.u_in, args.epsilon, args.dtype)
    if args.geometry_only:
        out = {"task_key": "theme-suboff-0101-0400-46", "lane": "X330", "geometry": _geometry_ratios(geom, grid, args.dtype)}
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=1)
            print(f"WROTE {args.out}")
        g = out["geometry"]
        print(f"vol_ratio={g['vol_ratio_soft_over_hard']:.6g} iface_ratio={g['iface_ratio_soft_over_hard']:.6g} band={g['band_cells']} v_soft={g['v_soft_cells']:.6g} v_hard={g['v_hard_cells']:.6g}")
        return 0
    steps = 20 if args.smoke else args.steps
    arms = ["soft", "hard"] if args.arm == "both" else [args.arm]

    out: dict = {
        "task_key": "theme-suboff-0101-0400-46",
        "lane": "X330",
        "config": {
            "L": args.L, "re": args.re, "u_in": args.u_in, "epsilon": args.epsilon,
            "dtype": args.dtype, "steps": steps, "init": "rest",
            "wall_method": "free-slip", "inlet": "equilibrium", "outlet": "copy",
            "tau": float(cfg.tau), "r_over_l": float(cfg.r_over_l),
            "ct_normalization": "Cd = fx / (0.5 rho0 u_in^2 pi D L), D = 2 r_over_l L (piDL basis, SuboffAdConfig.drag_coefficient)",
        },
        "geometry": _geometry_ratios(geom, grid, args.dtype),
        "arms": {},
    }
    for arm in arms:
        res = _run_arm(arm, cfg, geom, grid, steps, args.dtype,
                       ckpt_dir=args.ckpt_dir, resume_from=args.resume_from)
        hist = res["force_fx"]
        st = _tail_stats(hist)
        cd = float(cfg.drag_coefficient(torch.tensor(st["tail_mean_fx"], dtype=getattr(torch, args.dtype))))
        out["arms"][arm] = {
            "n_steps": res["n_steps"],
            "s_per_step": res["s_per_step"],
            "wall_s": res["wall_s"],
            "force_fx_full": hist,
            "force_fx_tail": hist[-50:],
            "tail_mean_fx": st["tail_mean_fx"],
            "cd_tail_mean": cd,
            "stationarity": st,
        }
    if len(out["arms"]) == 2:
        cs = out["arms"]["soft"]["cd_tail_mean"]
        ch = out["arms"]["hard"]["cd_tail_mean"]
        vol = out["geometry"]["vol_ratio_soft_over_hard"]
        iface = out["geometry"]["iface_ratio_soft_over_hard"]
        cd_ratio = cs / ch if ch not in (0, None) else None
        def _res(g):
            return (1.0 - g / cd_ratio) if (cd_ratio and g) else None
        r_vol, r_iface = _res(vol), _res(iface)
        def _verdict(r):
            if r is None:
                return "indeterminate"
            return "geometry-dominated (|residual|<0.5)" if abs(r) < 0.5 else "wall-dynamics-dominated (|residual|>=0.5)"
        out["decomposition"] = {
            "cd_soft": cs,
            "cd_hard": ch,
            "cd_ratio_soft_over_hard": cd_ratio,
            "vol_ratio_soft_over_hard": vol,
            "iface_ratio_soft_over_hard": iface,
            "residual_vol": r_vol,
            "residual_iface": r_iface,
            "verdict_vol": _verdict(r_vol),
            "verdict_iface": _verdict(r_iface),
            "sign_note": "residual<0: soft wall slipperier than the geometric ratio predicts (slip cancels part of the geometric effect); residual>0: mix/soft treatment adds drag beyond the geometric effect",
            "note": "iface_ratio = wetted-area proxy (primary for Re~1e3 friction+pressure mix); vol_ratio = displacement proxy (secondary). Both are a-priori (zero dynamics) and scale-dependent (see geometry table across L).",
        }
    if args.smoke:
        for arm in arms:
            print(f"SMOKE {arm}: s_per_step={out['arms'][arm]['s_per_step']:.4f} wall_s={out['arms'][arm]['wall_s']:.2f}")
        return 0
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print(f"WROTE {args.out}")
        d = out.get("decomposition")
        if d:
            print(f"cd_soft={d['cd_soft']:.6g} cd_hard={d['cd_hard']:.6g} cd_ratio={d['cd_ratio_soft_over_hard']:.6g} "
                  f"vol_ratio={d['vol_ratio_soft_over_hard']:.6g} residual={d['residual_1_minus_vol_over_cd']:.6g} "
                  f"verdict={d['verdict']}")
        for arm in arms:
            a = out["arms"][arm]
            print(f"{arm}: cd={a['cd_tail_mean']:.6g} {a['stationarity']['stationary_label']} "
                  f"half={a['stationarity']['half_diff_pct']}% slope={a['stationarity']['slope_pct']}% ci95={a['stationarity']['ci95_pct']}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
