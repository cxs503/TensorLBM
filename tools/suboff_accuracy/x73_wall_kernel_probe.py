#!/usr/bin/env python3
"""X73 single-level wall-kernel probe for the nested SUBOFF startup failure.

The nested frontend (``examples/suboff_nested_static_amr_smoke.py``) applies the
BFL wall kernel only on its finest AMR level.  This module reproduces the same
kernel on a single uniform grid (no AMR, periodic streaming) so that the wall
treatment can be varied independently of the interface, ghost and reflux code.

For every step the probe records

* the mass injected by the wall call (total and per-node extremum),
* the density range, the peak speed and the minimum population,
* the growth factor of the peak speed,

and it stops fail-closed on a non-finite state, on a peak speed above the
weakly-compressible gate or on a population below the health floor.

The first wall call on a uniform field is additionally compared with the
closed-form source of the two BFL branches:

    stationary wall, q < 1/2 :  d_rho = 6 * rho * (c_d . u) * w_d
    stationary wall, q >= 1/2:  d_rho = 3 * rho * (c_d . u) * w_d / q
    moving wall (u_w)         :  d_rho -= 6 * rho * (c_d . u_w) * w_d

which is what makes the ``wall_model_slip`` startup ramp (activation 0) leave a
residual source on every link with q > 1/2.

Nothing here produces a resistance coefficient: the probe is a startup
diagnostic and no C_T is claimed.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import C as C19
from tensorlbm.d3q19 import W_EXACT64
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.drag_pressure import SurfaceMesh, get_near_wall_3d
from tensorlbm.entropic_kbc import collide_kbc_d3q19, collide_natural_kbc_d3q19
from tensorlbm.interpolated_bc_suboff import compute_q_suboff
from tensorlbm.population_positivity import limit_nonequilibrium_for_positivity
from tensorlbm.solver3d import stream3d
from tensorlbm.suboff_cad import SuboffConfig, build_suboff_mask
from tensorlbm.surface_area_weights import bfl_surface_area_weights
from tensorlbm.wall_model import bfl_wall_function_3d
from tensorlbm.boundary.wall_model import compute_bfl_link_normal

HEALTH_POPULATION_FLOOR = 1.0e-8
SPEED_GATE = 0.3


def _moments(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rho = f.sum(0)
    c = C19.to(device=f.device, dtype=f.dtype)
    ux = (f * c[:, 0, None, None, None]).sum(0) / rho
    uy = (f * c[:, 1, None, None, None]).sum(0) / rho
    uz = (f * c[:, 2, None, None, None]).sum(0) / rho
    return rho, torch.stack([ux, uy, uz])


def predicted_source(
    bfl_mask: torch.Tensor,
    bfl_q: torch.Tensor,
    *,
    u: float,
    mode: str,
    activation: float,
) -> torch.Tensor:
    """Closed-form per-node density change of one BFL call on a uniform field.

    The streamed value that BFL overwrites is ``fp[opp_d](x + c_d)``; on a
    uniform field the two branches of :func:`bouzidi_bounce_back_d3q19` give
    ``6*rho*(c_d.u)*w_d`` for ``q < 1/2`` and ``3*rho*(c_d.u)*w_d/q`` for
    ``q >= 1/2``.  In ``wall_model_slip`` mode the moving-wall correction
    subtracts ``6*rho*(c_d.u_w)*w_d`` with
    ``u_w = u - activation * (u . n) * n`` and ``n`` the link normal of
    :func:`compute_bfl_link_normal`.
    """
    c = C19.to(dtype=torch.float64)
    w = W_EXACT64.to(dtype=torch.float64).view(19, 1, 1, 1)
    mask = bfl_mask.to(torch.float64)
    q = bfl_q.to(torch.float64).clamp_min(1.0e-12)
    cu = (c[:, 0] * u).view(19, 1, 1, 1)
    stationary = torch.where(
        bfl_q < 0.5,
        6.0 * cu * w,
        3.0 * cu * w / q,
    )
    source = stationary * mask
    if mode == "wall_model_slip":
        link_nx, link_ny, link_nz = compute_bfl_link_normal(bfl_mask)
        link_nx = link_nx.to(torch.float64)
        link_ny = link_ny.to(torch.float64)
        link_nz = link_nz.to(torch.float64)
        u_dot_n = u * link_nx
        uw_x = u - activation * u_dot_n * link_nx
        uw_y = -activation * u_dot_n * link_ny
        uw_z = -activation * u_dot_n * link_nz
        cu_w = (
            c[:, 0].view(19, 1, 1, 1) * uw_x.unsqueeze(0)
            + c[:, 1].view(19, 1, 1, 1) * uw_y.unsqueeze(0)
            + c[:, 2].view(19, 1, 1, 1) * uw_z.unsqueeze(0)
        )
        source = source - 6.0 * cu_w * w * mask
    return source.sum(0)


def build_case(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cpu")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    config = SuboffConfig()
    solid, geometry = build_suboff_mask(
        "bare_hull",
        args.nx,
        args.ny,
        args.nz,
        cx=args.cx,
        cy=args.cy,
        cz=args.cz,
        length=args.hull_length,
        config=config,
        device="cpu",
    )
    bfl_mask, bfl_q = compute_q_suboff(
        args.nx,
        args.ny,
        args.nz,
        args.cx,
        args.cy,
        args.cz,
        args.hull_length,
        hull_type="bare_hull",
        config=config,
        device=device,
        solid_mask=solid,
    )
    if args.q_mode == "half":
        bfl_q = torch.where(bfl_mask, torch.full_like(bfl_q, 0.5), bfl_q)
    elif args.q_mode == "clamped":
        bfl_q = torch.where(bfl_mask, bfl_q.clamp(args.q_min, args.q_max), bfl_q)
    near = get_near_wall_3d(solid)
    surface = SurfaceMesh.from_suboff(
        solid,
        near,
        args.cx,
        args.cy,
        args.cz,
        args.hull_length,
        args.hull_length / (2.0 * 8.57),
        config=config,
    )
    area_weight, _ = bfl_surface_area_weights(
        bfl_mask,
        (surface.nx_n, surface.ny_n, surface.nz_n),
        reference_area=float(geometry["wetted_area_lu2"]),
        boundary_mask=near,
    )
    rho0 = torch.ones((args.nz, args.ny, args.nx), dtype=dtype)
    zeros = torch.zeros_like(rho0)
    u_field = torch.full_like(rho0, float(args.u))
    f = equilibrium3d(rho0, u_field, zeros, zeros)
    return {
        "solid": solid,
        "geometry": geometry,
        "bfl_mask": bfl_mask,
        "bfl_q": bfl_q,
        "near": near,
        "surface": surface,
        "area_weight": area_weight,
        "f": f,
        "dtype": dtype,
    }


def collide(f: torch.Tensor, tau: float, args: argparse.Namespace) -> torch.Tensor:
    if args.collision == "natural_kbc":
        return collide_natural_kbc_d3q19(f, tau)
    if args.collision == "entropic_kbc":
        return collide_kbc_d3q19(f, tau=tau, max_iter=args.kbc_max_iterations)
    return collide_cumulant_d3q19(f, tau=tau, omega_b=args.omega_bulk, C_s=args.cs_smag)


def _install_frozen_wall_velocity(u: float) -> None:
    """Freeze the macroscopic state that the wall kernel recovers.

    ``bfl_wall_function_3d`` imports ``macroscopic3d`` from
    ``tensorlbm.d3q19`` inside its body, so the attribute of that module is
    the one the wall kernel resolves at call time.  The collision operators
    hold their own module-level reference and are therefore unaffected.
    """
    import tensorlbm.d3q19 as d3q19_module

    def frozen_macroscopic(f: torch.Tensor):
        rho = torch.ones(f.shape[1:], dtype=f.dtype, device=f.device)
        ux = torch.full_like(rho, float(u))
        zeros = torch.zeros_like(rho)
        return rho, ux, zeros, zeros

    d3q19_module.macroscopic3d = frozen_macroscopic


def run_case(args: argparse.Namespace) -> dict[str, Any]:
    if args.wall_velocity_feedback == "frozen":
        _install_frozen_wall_velocity(args.u)
    case = build_case(args)
    solid = case["solid"]
    f = case["f"]
    dtype = case["dtype"]
    tau = 3.0 * args.nu + 0.5
    solid_q = solid.unsqueeze(0).expand_as(f)
    records: list[dict[str, Any]] = []
    status = "completed"
    failure_step: int | None = None
    started = time.perf_counter()
    final_state: torch.Tensor | None = None
    predicted_first: float | None = None
    measured_first: float | None = None
    first_ratio: float | None = None
    for step in range(1, args.steps + 1):
        before = f
        collided = collide(before, tau, args)
        post_collision = torch.where(solid_q, before, collided)
        streamed = stream3d(post_collision)
        if step == 1:
            predicted = predicted_source(
                case["bfl_mask"],
                case["bfl_q"],
                u=args.u,
                mode=args.mode,
                activation=args.activation,
            )
            rho_in, _ = _moments(streamed.to(torch.float64))
            out_first = bfl_wall_function_3d(
                streamed,
                post_collision,
                solid,
                args.nu,
                case["bfl_mask"],
                case["bfl_q"],
                wall_law=args.wall_law,
                near_mask=case["near"],
                bfl_wall_mode=args.mode,
                wall_activation=1.0,
                wall_normal_activation=args.activation,
                wall_shear_activation=args.activation,
                stress_exchange_distance=1.0,
                wall_normals=(
                    case["surface"].nx_n,
                    case["surface"].ny_n,
                    case["surface"].nz_n,
                ),
                area_weight=case["area_weight"],
                apply_wall_stress=args.apply_wall_stress,
            )[0]
            rho_out, _ = _moments(out_first.to(torch.float64))
            delta = rho_out - rho_in
            measured_first = float(delta.abs().max())
            predicted_first = float(predicted.abs().max())
            first_ratio = measured_first / max(predicted_first, 1.0e-30)
        out = bfl_wall_function_3d(
            streamed,
            post_collision,
            solid,
            args.nu,
            case["bfl_mask"],
            case["bfl_q"],
            wall_law=args.wall_law,
            near_mask=case["near"],
            bfl_wall_mode=args.mode,
            wall_activation=1.0,
            wall_normal_activation=args.activation,
            wall_shear_activation=args.activation,
            stress_exchange_distance=1.0,
            wall_normals=(
                case["surface"].nx_n,
                case["surface"].ny_n,
                case["surface"].nz_n,
            ),
            area_weight=case["area_weight"],
            apply_wall_stress=args.apply_wall_stress,
        )[0]
        raw_minimum_population = float(out.min())
        limited_fraction = 0.0
        if args.positivity_limiter:
            out, positivity = limit_nonequilibrium_for_positivity(out)
            raw_minimum_population = float(positivity.minimum_population_before)
            limited_fraction = float(positivity.limited_fraction)
        f = out
        if args.dump_final_slice and step == args.steps:
            final_state = f.detach().clone()
        rho, u_vec = _moments(f.to(torch.float64))
        speed = u_vec.norm(dim=0)
        peak_index = int(speed.argmax())
        peak_z, peak_y, peak_x = (int(v) for v in torch.unravel_index(
            torch.tensor(peak_index), speed.shape))
        minimum_population = float(f.min())
        finite = bool(torch.isfinite(f).all())
        records.append(
            {
                "step": step,
                "rho_min": float(rho.min()),
                "rho_max": float(rho.max()),
                "peak_speed": float(speed.max()),
                "peak_zyx": [peak_z, peak_y, peak_x],
                "minimum_population": minimum_population,
                "raw_minimum_population": raw_minimum_population,
                "positivity_limited_fraction": limited_fraction,
                "finite": finite,
            }
        )
        if not finite:
            status = "non_finite"
            failure_step = step
            break
        if float(speed.max()) > SPEED_GATE:
            status = "speed_gate"
            failure_step = step
            break
        if minimum_population < HEALTH_POPULATION_FLOOR:
            status = "population_floor"
            failure_step = step
            break
    final_slice = None
    if args.dump_final_slice and final_state is not None:
        rho_final, u_final = _moments(final_state.to(torch.float64))
        mid = final_state.shape[1] // 2
        final_slice = {
            "plane": "z-mid",
            "z_index": int(mid),
            "density": rho_final[mid].tolist(),
            "speed": u_final.norm(dim=0)[mid].tolist(),
            "solid": solid[mid].tolist(),
        }
    peak_series = [record["peak_speed"] for record in records]
    growth = None
    if len(peak_series) >= 3 and peak_series[0] > 0:
        growth = (peak_series[-1] / peak_series[0]) ** (1.0 / max(len(peak_series) - 1, 1))
    return {
        "label": args.label,
        "status": status,
        "failure_step": failure_step,
        "steps_requested": args.steps,
        "steps_completed": len(records),
        "mode": args.mode,
        "activation": args.activation,
        "apply_wall_stress": args.apply_wall_stress,
        "q_mode": args.q_mode,
        "wall_velocity_feedback": args.wall_velocity_feedback,
        "u": args.u,
        "nu": args.nu,
        "tau": tau,
        "reynolds": args.u * args.hull_length / args.nu,
        "collision": args.collision,
        "cs_smag": args.cs_smag,
        "dtype": args.dtype,
        "hull_length": args.hull_length,
        "grid": [args.nz, args.ny, args.nx],
        "solid_cells": int(solid.sum()),
        "boundary_links": int(case["bfl_mask"].sum()),
        "minimum_bfl_q": float(case["bfl_q"][case["bfl_mask"]].min()),
        "maximum_bfl_q": float(case["bfl_q"][case["bfl_mask"]].max()),
        "first_call_measured_source": measured_first,
        "first_call_predicted_source": predicted_first,
        "first_call_ratio": first_ratio,
        "peak_speed_growth_per_step": growth,
        "final_peak_speed": peak_series[-1] if peak_series else None,
        "final_minimum_population": records[-1]["minimum_population"] if records else None,
        "wall_s": time.perf_counter() - started,
        "records": records,
        "final_slice": final_slice,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--label", default="case")
    result.add_argument("--nx", type=int, default=200)
    result.add_argument("--ny", type=int, default=36)
    result.add_argument("--nz", type=int, default=36)
    result.add_argument("--hull-length", type=float, default=80.0)
    result.add_argument("--cx", type=float, default=100.0)
    result.add_argument("--cy", type=float, default=18.0)
    result.add_argument("--cz", type=float, default=18.0)
    result.add_argument("--u", type=float, default=0.06)
    result.add_argument("--nu", type=float, default=3.6e-5)
    result.add_argument("--steps", type=int, default=40)
    result.add_argument("--mode", choices=("stationary", "wall_model_slip"), default="wall_model_slip")
    result.add_argument("--activation", type=float, default=1.0)
    result.add_argument("--apply-wall-stress", action=argparse.BooleanOptionalAction, default=False)
    result.add_argument("--q-mode", choices=("suboff", "half", "clamped"), default="suboff")
    result.add_argument("--q-min", type=float, default=0.25)
    result.add_argument("--q-max", type=float, default=0.75)
    result.add_argument("--collision", choices=("cumulant", "natural_kbc", "entropic_kbc"), default="cumulant")
    result.add_argument("--cs-smag", type=float, default=0.0)
    result.add_argument("--omega-bulk", type=float, default=1.0)
    result.add_argument("--kbc-max-iterations", type=int, default=12)
    result.add_argument("--wall-law", default="musker")
    result.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    result.add_argument("--positivity-limiter", action=argparse.BooleanOptionalAction, default=True)
    result.add_argument(
        "--wall-velocity-feedback",
        choices=("local", "frozen"),
        default="local",
        help=(
            "local: the wall kernel reads the instantaneous pre-stream velocity "
            "(production behaviour); frozen: the macroscopic recovery inside the "
            "wall kernel is replaced by the uniform initial state so the wall "
            "velocity stops tracking the local fluid velocity"
        ),
    )
    result.add_argument("--output", type=Path)
    result.add_argument(
        "--dump-final-slice",
        action="store_true",
        help="store the mid-plane density, speed and solid mask of the last executed step",
    )
    return result


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    payload = run_case(args)
    text = json.dumps(payload, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    summary = {key: value for key, value in payload.items() if key != "records"}
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
