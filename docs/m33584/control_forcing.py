#!/usr/bin/env python3
"""Diagnostic Guo-forcing variants for the oscillatory-cylinder benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import tensorlbm.oscillatory_cylinder_inertia as oci
from tensorlbm.d2q9 import C, _w_for, equilibrium, macroscopic


def apply_guo_variant(f: torch.Tensor, force: torch.Tensor, tau: float, variant: str) -> torch.Tensor:
    rho, ux, uy = macroscopic(f)
    rho_safe = rho.clamp(min=1e-12)
    fx, fy = force
    ux_shift = ux + 0.5 * fx / rho_safe
    uy_shift = uy + 0.5 * fy / rho_safe

    if variant in ("shift", "feq_shift_source_u"):
        ux_eq, uy_eq = ux_shift, uy_shift
    else:
        ux_eq, uy_eq = ux, uy
    if variant in ("shift", "feq_u_source_shift"):
        ux_src, uy_src = ux_shift, uy_shift
    else:
        ux_src, uy_src = ux, uy

    feq = equilibrium(rho, ux_eq, uy_eq)
    f_post = f - (f - feq) / tau

    c = C.to(f.device).to(f.dtype)
    w = _w_for(f.dtype, f.device).view(9, 1, 1)
    cx = c[:, 0].view(9, 1, 1)
    cy = c[:, 1].view(9, 1, 1)
    cF = cx * fx.unsqueeze(0) + cy * fy.unsqueeze(0)
    uF = ux_src * fx + uy_src * fy
    cu = cx * ux_src.unsqueeze(0) + cy * uy_src.unsqueeze(0)
    attenuation = 1.0 if variant == "guo_exact" else (1.0 - 0.5 / tau)
    source = attenuation * w * (3.0 * (cF - uF.unsqueeze(0)) + 9.0 * cu * cF)
    return f_post + source


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=12)
    ap.add_argument("--box", type=float, default=12.0)
    ap.add_argument("--beta", type=float, default=100.0)
    ap.add_argument("--KC", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2700)
    ap.add_argument("--transient", type=float, default=1.5)
    ap.add_argument("--variant", choices=["shift", "unshift", "feq_shift_source_u", "feq_u_source_shift", "guo_exact"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    oci.apply_guo_forcing = lambda f, force, tau: apply_guo_variant(f, force, tau, args.variant)
    u0 = 0.04
    period_steps = int(round(args.KC * args.D / u0))
    measure = float(round(args.steps / period_steps - args.transient))
    case = oci.ArmCase(
        name=f"{args.variant}_beta{args.beta:g}_D{args.D}",
        D=args.D,
        kc=args.KC,
        beta=args.beta,
        u0=u0,
        box=args.box,
        transient=args.transient,
        measure=measure,
    )
    result, trace = oci.run_arm(case, threads=1)
    result["diagnostic_forcing"] = args.variant
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    np.savez(args.out.with_suffix(".npz"), **trace)
    print(json.dumps(result["kpi"], indent=2))


if __name__ == "__main__":
    main()
