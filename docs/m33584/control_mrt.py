#!/usr/bin/env python3
"""Diagnostic: MRT collision + momentum-conserving Guo forcing for the oscillatory-cylinder case.

This is not the declared benchmark model.  It tests whether the R1 excess
blockage is a BGK collision/boundary error before any production change is
considered.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import tensorlbm.oscillatory_cylinder_inertia as oci
from tensorlbm.d2q9 import _c_on, _w_for, equilibrium, macroscopic
from tensorlbm.solver import collide_mrt


def apply_trt_guo(f: torch.Tensor, force: torch.Tensor, tau: float) -> torch.Tensor:
    """MRT collision plus an exactly momentum-conserving Guo source.

    MRT conserves the momentum moments, so the BGK velocity-shift device would
    under-inject the body force.  The explicit source below has zero mass
    moment and momentum moment exactly equal to the applied force.
    """
    rho, ux, uy = macroscopic(f)
    f_post = collide_mrt(f, tau)

    fx, fy = force
    c = _c_on(f.device).to(f.dtype)
    w = _w_for(f.dtype, f.device).view(9, 1, 1)
    cx = c[:, 0].view(9, 1, 1)
    cy = c[:, 1].view(9, 1, 1)
    cu = cx * ux.unsqueeze(0) + cy * uy.unsqueeze(0)
    cf = cx * fx.unsqueeze(0) + cy * fy.unsqueeze(0)
    uf = ux * fx + uy * fy
    source = w * (3.0 * (cf - uf.unsqueeze(0)) + 9.0 * cu * cf)
    return f_post + source


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=12)
    ap.add_argument("--box", type=float, default=12.0)
    ap.add_argument("--beta", type=float, default=100.0)
    ap.add_argument("--KC", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2700)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    oci.apply_guo_forcing = apply_trt_guo
    u0 = 0.04
    period_steps = int(round(args.KC * args.D / u0))
    transient = 1.5
    measure = float(round(args.steps / period_steps - transient))
    case = oci.ArmCase(
        name=f"trt_beta{args.beta:g}_D{args.D}",
        D=args.D,
        kc=args.KC,
        beta=args.beta,
        u0=u0,
        box=args.box,
        transient=transient,
        measure=measure,
    )
    result, trace = oci.run_arm(case, threads=1)
    result["diagnostic_collision"] = "MRT (s_e=1.64/s_eps=1.54/s_q=1.7) + exact-momentum Guo"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    np.savez(args.out.with_suffix(".npz"), **trace)
    print(json.dumps(result["kpi"], indent=2))


if __name__ == "__main__":
    main()
