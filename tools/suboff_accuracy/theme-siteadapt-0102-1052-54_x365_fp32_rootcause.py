#!/usr/bin/env python3
"""X365 fp32 GEMM-vs-eager divergence root-cause diagnosis (task theme-siteadapt-0102-1052-54).

X365 (merged) measured the production SUBOFF chain (L=12, Re=1000, u_in=0.06,
soft geometry, 8-operator phase order) with a GEMM-wrapped collision vs the
eager collision and reported:

  fp64: max_rel_diff = 2.60e-14  (PASS, gate 1e-6)
  fp32: max_rel_diff grows with step count:
        10 steps 7.4e-6 / 20 steps 9.25e-6 / 30 steps 1.19e-5  (gate 1e-5 FAIL)

X365 recorded the symptom but not the cause.  This tool decides between:

  H1 (inherent roundoff): the GEMM path is mathematically identical to eager;
     the fp32 divergence is floating-point roundoff from the reformulated
     collision (matrix product vs elementwise sums), of order
     eps_fp32 * (number of terms), accumulating linearly / sub-linearly.
  H2 (algorithmic defect): the GEMM path has a systematic per-step difference
     (missing term / different collision form / boundary handling) that makes
     the divergence grow super-linearly or carry a systematic bias.

Design (four arms + fp64 roundoff-floor control):
  arm A: eager fp64      arm B: gemm fp64
  arm C: eager fp32      arm D: gemm fp32
  - identical production chain, 10 warmup steps, measure at 10/20/30 steps
  - save the full f field (19 x nz x ny x nx) + force proxy at each measure step
  - analysis pairs same-dtype arms, fits the growth law d(n) ~ n^alpha, and
    compares R = d_fp32(30)/d_fp64(30) against the machine-eps ratio
    eps_fp32/eps_fp64 (computed from torch.finfo, not hardcoded).

Pre-registered decision rule (see claims/<task_key>.md):
  H1 holds  <=>  R in [0.1, 10] x (eps_fp32/eps_fp64)  AND  alpha <= 1.2
  otherwise H2 (report first violating step, worst channel, force-proxy diff).

Usage:
  # one arm (each ~40 s for 30 measure steps at L=12; run as separate commands)
  python .../theme-siteadapt-0102-1052-54_x365_fp32_rootcause.py arm \
      --path eager --dtype fp32 --steps 30 --out /tmp/arm_eager_fp32.npz
  # analysis (fast, <10 s)
  python .../theme-siteadapt-0102-1052-54_x365_fp32_rootcause.py analyze \
      --a /tmp/arm_eager_fp64.npz --b /tmp/arm_gemm_fp64.npz \
      --c /tmp/arm_eager_fp32.npz --d /tmp/arm_gemm_fp32.npz \
      --out <repo>/docs/suboff_accuracy/theme-siteadapt-0102-1052-54_x365_fp32_rootcause.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorlbm.autograd_path import (  # noqa: E402
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
)
from tensorlbm.d3q19 import equilibrium3d  # noqa: E402
from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402
from tensorlbm.suboff_ad import SuboffAdGeometry, SuboffGrid  # noqa: E402

DEFAULT_MEASURE = (10, 20, 30)
WARMUP = 10
THREADS = 8  # fixed across all arms so threading is not a confound


def _build_chain(L: int, dtype: torch.dtype, device: str = "cpu"):
    """Rebuild the exact X365 production chain (L=12 default)."""
    nx, ny, nz = int(6 * L), int(2.1 * L), int(2.1 * L)
    Re = 1000.0
    u_in = 0.06
    tau = 0.5 + 3.0 * u_in * L / Re
    grid = SuboffGrid.big(L)
    mults = {"l_over_d_mult": 1.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0}
    soft = SuboffAdGeometry(grid=grid, mults=mults, epsilon=0.5, device=device, dtype=dtype)
    inlet = InletSpec(ux=u_in, rho0=1.0)
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    rho0 = torch.full((nz, ny, nx), 1.0, dtype=dtype, device=device)
    ux_in = torch.full((nz, ny, nx), u_in, dtype=dtype, device=device)
    uy_in = torch.zeros_like(ux_in)
    uz_in = torch.zeros_like(ux_in)
    feq = equilibrium3d(rho0, ux_in, uy_in, uz_in)
    return feq, tau, soft, inlet, outlet, walls, (nx, ny, nz)


def _step(path: str, f, tau, soft, inlet, outlet, walls):
    if path == "eager":
        return differentiable_step(f, tau=tau, soft=soft, inlet=inlet, outlet=outlet, walls=walls)
    if path == "gemm":
        return differentiable_step_gemm(
            f, tau=tau, soft=soft, inlet=inlet, outlet=outlet, walls=walls
        )
    raise ValueError(path)


def cmd_arm(args) -> int:
    torch.set_num_threads(THREADS)
    dtype = torch.float32 if args.dtype == "fp32" else torch.float64
    feq, tau, soft, inlet, outlet, walls, shape = _build_chain(args.L, dtype)
    f = feq.clone()
    t0 = time.perf_counter()
    for _ in range(WARMUP):
        f = _step(args.path, f, tau, soft, inlet, outlet, walls)
    t_warm = time.perf_counter() - t0
    measure = [s for s in args.measure if s <= args.steps] or [args.steps]
    fields = {}
    forces = {}
    t0 = time.perf_counter()
    for s in range(1, args.steps + 1):
        f = _step(args.path, f, tau, soft, inlet, outlet, walls)
        if s in measure:
            fields[f"step_{s}"] = f.detach().cpu().numpy()
            forces[f"step_{s}"] = float((f[2] - f[8]).sum().item())
    t_meas = time.perf_counter() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        **fields,
        force=np.array([forces[f"step_{s}"] for s in measure]),
        meta=np.array(
            [
                f"path={args.path}|dtype={args.dtype}|L={args.L}"
                f"|steps={args.steps}|warmup={WARMUP}|threads={THREADS}"
                f"|shape={shape}|t_warm={t_warm:.3f}|t_meas={t_meas:.3f}"
            ]
        ),
    )
    print(
        f"arm {args.path}/{args.dtype} L={args.L} steps={args.steps} "
        f"t_warm={t_warm:.2f}s t_meas={t_meas:.2f}s "
        f"({t_meas / args.steps:.3f} s/step) -> {args.out}"
    )
    return 0


def _load(path: str):
    z = np.load(path)
    meta = str(z["meta"][0])
    fields = {int(k.split("_")[1]): z[k] for k in z.files if k.startswith("step_")}
    steps = sorted(fields)
    force = {s_: float(v) for s_, v in zip(steps, z["force"])}
    return meta, fields, force


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(a - b)
    return float((d / (np.abs(a) + 1e-30)).max())


def _fit_alpha(d: dict[int, float]) -> float:
    """Fit d(n) ~ C n^alpha over the measure steps (log-log least squares)."""
    ns = np.array(sorted(d), dtype=float)
    ds = np.array([d[n] for n in sorted(d)], dtype=float)
    if (ds <= 0).any():
        return float("nan")
    ln_n = np.log(ns)
    ln_d = np.log(ds)
    alpha = float(np.polyfit(ln_n, ln_d, 1)[0])
    return alpha


def cmd_analyze(args) -> int:
    meta_a, fa, foa = _load(args.a)
    meta_b, fb, fob = _load(args.b)
    meta_c, fc, foc = _load(args.c)
    meta_d, fd, fod = _load(args.d)

    steps64 = sorted(set(fa) & set(fb))
    steps32 = sorted(set(fc) & set(fd))
    d64 = {s: _max_rel(fa[s], fb[s]) for s in steps64}
    d32 = {s: _max_rel(fc[s], fd[s]) for s in steps32}
    force64 = {s: abs(foa[s] - fob[s]) / (abs(foa[s]) + 1e-30) for s in steps64}
    force32 = {s: abs(foc[s] - fod[s]) / (abs(foc[s]) + 1e-30) for s in steps32}

    eps32 = float(torch.finfo(torch.float32).eps)
    eps64 = float(torch.finfo(torch.float64).eps)
    eps_ratio = eps32 / eps64
    common = sorted(set(d64) & set(d32))
    s_ref = common[-1]
    R = d32[s_ref] / d64[s_ref] if d64[s_ref] > 0 else float("inf")
    R_lo, R_hi = 0.1 * eps_ratio, 10.0 * eps_ratio
    alpha64 = _fit_alpha(d64)
    alpha32 = _fit_alpha(d32)

    h1 = (R_lo <= R <= R_hi) and (alpha32 <= 1.2)
    verdict = "H1_inherent_roundoff" if h1 else "H2_algorithmic_defect"

    # X365 archived symptom numbers (for reproducibility cross-check)
    x365_fp32 = {10: 7.4e-6, 20: 9.25e-6, 30: 1.19e-5}
    x365_repro = {
        s: (d32[s] / x365_fp32[s] if x365_fp32[s] > 0 else float("nan"))
        for s in sorted(set(d32) & set(x365_fp32))
    }

    out = {
        "task_key": "theme-siteadapt-0102-1052-54",
        "lane": "X365-rootcause",
        "target": "X365 (m38105) fp32 partial-fail root cause",
        "arms": {
            "A_eager_fp64": meta_a,
            "B_gemm_fp64": meta_b,
            "C_eager_fp32": meta_c,
            "D_gemm_fp32": meta_d,
        },
        "d_fp64_max_rel": d64,
        "d_fp32_max_rel": d32,
        "force_rel_fp64": force64,
        "force_rel_fp32": force32,
        "eps_fp32": eps32,
        "eps_fp64": eps64,
        "eps_ratio_theory": eps_ratio,
        "R_d32_over_d64_at_sref": R,
        "s_ref": s_ref,
        "R_band": [R_lo, R_hi],
        "alpha_fp64": alpha64,
        "alpha_fp32": alpha32,
        "alpha_gate": 1.2,
        "x365_fp32_archived": x365_fp32,
        "x365_repro_ratio_this_over_x365": x365_repro,
        "h1_roundoff": bool(h1),
        "verdict": verdict,
        "decision_rule": ("H1 <=> R in [0.1,10]x eps_ratio AND alpha_fp32 <= 1.2; else H2"),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "d_fp64_max_rel",
                    "d_fp32_max_rel",
                    "R_d32_over_d64_at_sref",
                    "s_ref",
                    "R_band",
                    "eps_ratio_theory",
                    "alpha_fp32",
                    "alpha_fp64",
                    "x365_repro_ratio_this_over_x365",
                    "verdict",
                )
            },
            indent=2,
            default=str,
        )
    )
    print(f"-> {args.out}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("arm")
    pa.add_argument("--path", choices=["eager", "gemm"], required=True)
    pa.add_argument("--dtype", choices=["fp32", "fp64"], required=True)
    pa.add_argument("--steps", type=int, default=30)
    pa.add_argument("--L", type=int, default=12)
    pa.add_argument("--out", required=True)
    pa.add_argument("--measure", type=int, nargs="+", default=list(DEFAULT_MEASURE))
    pa.set_defaults(fn=cmd_arm)
    pz = sub.add_parser("analyze")
    pz.add_argument("--a", required=True, help="eager fp64 npz")
    pz.add_argument("--b", required=True, help="gemm fp64 npz")
    pz.add_argument("--c", required=True, help="eager fp32 npz")
    pz.add_argument("--d", required=True, help="gemm fp32 npz")
    pz.add_argument("--out", required=True)
    pz.set_defaults(fn=cmd_analyze)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
