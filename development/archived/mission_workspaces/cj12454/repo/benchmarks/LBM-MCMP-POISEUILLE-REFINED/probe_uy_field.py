#!/usr/bin/env python3
"""Diagnostic probe for LBM-MCMP-POISEUILLE-REFINED: where does the spurious current live?

This is **not** the scored benchmark (that is ``run.py``).  It replays exactly
the benchmark configuration through the same collision / streaming / bounce-back
/ Guo path and records the *field* information that the benchmark record does
not carry:

  * the x-averaged mixture transverse velocity ``u_y(y)`` (where the parasitic
    current sits: diffuse interface or walls),
  * the 2-D fields ``alpha(x, y)`` and ``u_y(x, y)`` (for the field map figure),
  * the time history of ``max|u_y|`` (plateau vs decaying transient),
  * the interface-band residual ``S_ifc`` (|alpha - 0.5| < 0.25) next to the bulk
    maximum, so that the failure mode can be attributed.

Usage (cluster)::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/probe_uy_field.py \
        --steps 30000 --out benchmarks/LBM-MCMP-POISEUILLE-REFINED/evidence/probe_uy.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import CS2  # noqa: E402
from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.multiphase import collide_sc_two_component  # noqa: E402
from tensorlbm.solver import stream  # noqa: E402


def main(argv=None) -> int:
    case = json.load(open(os.path.join(_HERE, "case.json")))
    p = case["params"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=int, default=p["ny"])
    ap.add_argument("--nx", type=int, default=p["nx"])
    ap.add_argument("--Gx", type=float, default=p["G_x"])
    ap.add_argument("--G12", type=float, default=p["G_12"])
    ap.add_argument("--steps", type=int, default=p["steps"])
    ap.add_argument("--tau-lower", type=float, default=p["tau_lower"])
    ap.add_argument("--tau-upper", type=float, default=p["tau_upper"])
    ap.add_argument("--rho-heavy", type=float, default=p["rho_heavy"])
    ap.add_argument("--rho-light", type=float, default=p["rho_light"])
    ap.add_argument("--interface-width", type=float, default=p["interface_width"])
    ap.add_argument("--f", type=float, default=p["f"])
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--out", default="runs/mcmp_refined_probe_uy.json")
    ap.add_argument("--state", default=None, help="checkpoint path (enables resume)")
    ap.add_argument("--resume", action="store_true", help="continue from --state")
    ap.add_argument(
        "--time-budget",
        type=float,
        default=None,
        help="wall-clock seconds per invocation; the probe checkpoints and stops when exceeded",
    )
    args = ap.parse_args(argv)

    ny, nx = args.ny, args.nx
    H = float(ny - 2)
    half = args.f * H + 0.5
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True

    ys = torch.arange(ny, dtype=torch.float32).view(ny, 1).expand(ny, nx)
    alpha0 = 0.5 * (1.0 - torch.tanh((ys - float(half)) / args.interface_width))
    rho1 = args.rho_heavy * alpha0 + args.rho_light * (1.0 - alpha0)
    rho2 = args.rho_light * alpha0 + args.rho_heavy * (1.0 - alpha0)
    z = torch.zeros((ny, nx))
    f1 = equilibrium(rho1, z, z)
    f2 = equilibrium(rho2, z, z)

    t0 = time.time()
    hist = []
    start_step = 1
    if args.resume and args.state and os.path.exists(args.state):
        ck = torch.load(args.state, weights_only=False)
        f1, f2 = ck["f1"], ck["f2"]
        start_step = int(ck["step"]) + 1
        hist = ck["hist"]
        print(f"resumed from {args.state} at step {ck['step']}", flush=True)
    for step in range(start_step, args.steps + 1):
        f1, f2 = collide_sc_two_component(
            f1,
            f2,
            G_12=args.G12,
            tau1=args.tau_lower,
            tau2=args.tau_upper,
            gx=args.Gx,
            solid_mask=wall,
            u_eq="viscous",
            force_scheme="guo",
            wall_mode="mirror",
            sc_form="standard",
        )
        f1, f2 = stream(f1), stream(f2)
        f1, f2 = bounce_back_cells(f1, wall), bounce_back_cells(f2, wall)
        if step % args.sample_every and step != args.steps:
            continue
        r1, ux1, uy1 = macroscopic(f1)
        r2, ux2, uy2 = macroscopic(f2)
        rho_tot = torch.clamp(r1 + r2, min=1e-12)
        uy_mix = (r1 * uy1 + r2 * uy2) / rho_tot
        ux_mix = (r1 * ux1 + r2 * ux2) / rho_tot
        alpha = ((r1 - args.rho_light) / (args.rho_heavy - args.rho_light)).clamp(0.0, 1.0)
        band = (alpha - 0.5).abs() < 0.25
        uy_band = uy_mix[band]
        uy_prof = uy_mix.mean(dim=1)
        ux_prof = ux_mix.mean(dim=1)
        al_prof = alpha.mean(dim=1)
        jmax = int(uy_prof[1:-1].abs().argmax().item()) + 1
        hist.append(
            dict(
                step=step,
                uy_bulk_max=float(uy_mix[1:-1].abs().max()),
                uy_band_max=float(uy_band.abs().max()) if uy_band.numel() else 0.0,
                ux_max=float(ux_mix[1:-1].abs().max()),
                row_of_max_uy=jmax,
                interface_row=half,
                wall_rows=[0, ny - 1],
            )
        )
        if (
            args.time_budget is not None
            and (time.time() - t0) > args.time_budget
            and step < args.steps
            and args.state
        ):
            torch.save(dict(f1=f1, f2=f2, step=step, hist=hist), args.state)
            print(
                f"checkpoint written at step {step} (time budget reached); "
                f"resume with --resume --state {args.state}",
                flush=True,
            )
            return 3
        if step == args.steps:
            final = dict(
                uy_profile=uy_prof.tolist(),
                ux_profile=ux_prof.tolist(),
                alpha_profile=al_prof.tolist(),
                alpha_field=alpha.tolist(),
                uy_field=uy_mix.tolist(),
                ux_field=ux_mix.tolist(),
            )

    nu_lo = CS2 * (args.tau_lower - 0.5)
    nu_up = CS2 * (args.tau_upper - 0.5)
    out = dict(
        case=case["code"],
        mission_id=case["mission_id"],
        purpose="diagnostic probe: spatial structure and time history of the spurious current",
        config=vars(args),
        viscosities={"nu_lower": nu_lo, "nu_upper": nu_up},
        runtime_s=time.time() - t0,
        history=hist,
        **final,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(
        f"probe -> {args.out}: max|u_y| = {hist[-1]['uy_bulk_max']:.6f} at row "
        f"{hist[-1]['row_of_max_uy']} (interface row {half:.1f}), "
        f"band max = {hist[-1]['uy_band_max']:.6f}, u_max = {hist[-1]['ux_max']:.6f}, "
        f"ratio = {hist[-1]['uy_bulk_max'] / max(hist[-1]['ux_max'], 1e-30):.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
