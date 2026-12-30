#!/usr/bin/env python3
"""X255 SUBOFF D3Q19 vs D3Q27 lattice C_T sensitivity runner (theme T01).

Self-contained and deliberately lattice-symmetric: both arms share the same
analytic bare-hull mask, the same control-volume force observer, the same
analytic wetted-area normalization, the same half-way bounce-back wall, the
same far-field boundary and the same stationarity assessor.  Only the lattice
tables (directions / weights / opposite), the equilibrium, the macroscopic
moments and the streaming differ between the D3Q19 and D3Q27 arms.  The
collision is the same single-relaxation-time BGK formula
``f_post = f + (f_eq - f) / tau`` evaluated with each lattice's own
equilibrium and moments, so the comparison isolates the lattice choice rather
than a collision-implementation difference.

The runner writes one structured JSON result per invocation and never treats
log text as the result source.  It is a container-scale diagnostic: at the
hull lengths it can afford the run is not protocol-stationary, so the
absolute C_T is a coarse-grid transient and only the *relative* difference
between the two lattices at the same state is the discriminating quantity.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tensorlbm.control_volume_force import observe_control_volume_force
from tensorlbm.force_convergence import assess_force_stationarity
from tensorlbm.suboff_cad import (
    SuboffConfig,
    SuboffHullType,
    build_suboff_mask,
    suboff_analytic_wetted_area,
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    # bool must be checked before int: in Python bool is a subclass of int.
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def get_lattice(name: str, device: torch.device) -> dict:
    """Return a lattice descriptor with a uniform API for D3Q19 / D3Q27."""
    if name == "d3q19":
        from tensorlbm.d3q19 import C, OPPOSITE, equilibrium3d, macroscopic3d

        return {
            "name": "D3Q19",
            "Q": 19,
            "C": C.to(device),
            "OPPOSITE": OPPOSITE.to(device),
            "eq": equilibrium3d,
            "macro": macroscopic3d,
        }
    if name == "d3q27":
        from tensorlbm.d3q27 import C, OPPOSITE, equilibrium27, macroscopic27

        return {
            "name": "D3Q27",
            "Q": 27,
            "C": C.to(device),
            "OPPOSITE": OPPOSITE.to(device),
            "eq": equilibrium27,
            "macro": macroscopic27,
        }
    raise ValueError(f"unknown lattice {name!r}")


def _bgk(f: torch.Tensor, lat: dict, tau: float) -> torch.Tensor:
    """Single-relaxation-time BGK with the lattice's own equilibrium/moments."""
    rho, ux, uy, uz = lat["macro"](f)
    f_eq = lat["eq"](rho, ux, uy, uz)
    return f + (f_eq - f) / tau


def _stream(f: torch.Tensor, lat: dict) -> torch.Tensor:
    """Periodic pull streaming using the lattice direction table."""
    q = lat["Q"]
    c = lat["C"]
    out = torch.empty_like(f)
    out[0].copy_(f[0])
    for d in range(1, q):
        sx, sy, sz = (int(v) for v in c[d].tolist())
        out[d].copy_(torch.roll(f[d], shifts=(sz, sy, sx), dims=(0, 1, 2)))
    return out


def _far_field_inplace(f: torch.Tensor, feq: torch.Tensor) -> None:
    """Lattice-agnostic far-field boundary (inlet equilibrium, copy outlet)."""
    feq = feq.view(f.shape[0], 1, 1)
    f[:, :, :, 0] = feq
    f[:, :, :, -1] = f[:, :, :, -2]
    f[:, :, 0, :] = feq
    f[:, :, -1, :] = feq
    f[:, 0, :, :] = feq
    f[:, -1, :, :] = feq


def _bounce_back_inplace(f: torch.Tensor, solid_flat: torch.Tensor, lat: dict) -> None:
    """Half-way bounce-back at solid cells, generic over the lattice size."""
    q = lat["Q"]
    opp = lat["OPPOSITE"]
    flat = f.view(q, -1)
    values = flat[:, solid_flat].clone()
    for d in range(q):
        flat[int(opp[d]), solid_flat] = values[d]


def _control_volume_box(
    nz: int, ny: int, nx: int, cx: float, cy: float, cz: float,
    length: float, radius: float, device: torch.device,
) -> torch.Tensor:
    """Boolean control volume: a box enclosing the hull, strictly interior."""
    margin = max(2, int(round(0.08 * length)))
    x0 = int(math.floor(cx - length / 2.0)) - margin
    x1 = int(math.ceil(cx + length / 2.0)) + margin + 1
    cross = int(math.ceil(radius)) + margin + 1
    y0 = int(round(cy)) - cross + 1
    y1 = int(round(cy)) + cross
    z0 = int(round(cz)) - cross + 1
    z1 = int(round(cz)) + cross
    cv = torch.zeros(nz, ny, nx, dtype=torch.bool, device=device)
    cv[z0:z1, y0:y1, x0:x1] = True
    return cv


def run_case(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    lat = get_lattice(args.lattice, device)
    q = lat["Q"]

    length = float(args.L)
    re = float(args.re)
    ma = float(args.ma)
    u_in = ma / math.sqrt(3.0)
    nu_lat = u_in * length / re
    tau = 3.0 * nu_lat + 0.5
    if not tau > 0.5:
        raise ValueError("tau must exceed 0.5")

    nx = int(round(args.domain_x_l * length))
    ny = 2 * int(round(args.domain_y_l * length / 2.0)) + 1
    nz = ny
    cx = 0.40 * nx
    cy = float(ny // 2)
    cz = float(nz // 2)
    config = SuboffConfig()
    radius = config.r_over_l * length

    solid, _stats = build_suboff_mask(
        SuboffHullType.BARE_HULL,
        nx=nx, ny=ny, nz=nz,
        cx=cx, cy=cy, cz=cz,
        length=length,
        config=config,
        device="cpu",
    )
    solid = solid.to(device)
    solid_flat = solid.view(-1).nonzero(as_tuple=False).flatten()
    analytic_area = suboff_analytic_wetted_area(length, config=config)
    cv = _control_volume_box(nz, ny, nx, cx, cy, cz, length, radius, device)

    one = torch.ones((1, 1, 1), dtype=torch.float32, device=device)
    zero3 = torch.zeros((1, 1, 1), dtype=torch.float32, device=device)
    rho0 = torch.ones((nz, ny, nx), dtype=torch.float32, device=device)
    ux0 = torch.full((nz, ny, nx), u_in, dtype=torch.float32, device=device)
    zero = torch.zeros_like(rho0)
    f = lat["eq"](rho0, ux0, zero, zero)
    feq_rest = lat["eq"](one, zero3, zero3, zero3).view(q)
    f.view(q, -1)[:, solid_flat] = feq_rest[:, None]
    feq_far = lat["eq"](one, torch.full_like(one, u_in), zero3, zero3).view(q)

    flow_through_steps = nx / u_in
    warmup_steps = int(math.ceil(args.warmup_frac * args.steps))
    sample_interval = int(args.sample_interval)
    dynamic_pressure = 0.5 * u_in * u_in
    force_denominator = dynamic_pressure * analytic_area

    samples: list[list[float]] = []
    completed_steps = 0
    for step in range(1, args.steps + 1):
        is_sample = step > warmup_steps and (step - warmup_steps - 1) % sample_interval == 0
        f_old = f.clone() if is_sample else None
        f_post = _bgk(f, lat, tau)
        f_new = _stream(f_post, lat)
        _far_field_inplace(f_new, feq_far)
        _bounce_back_inplace(f_new, solid_flat, lat)
        if is_sample:
            force = observe_control_volume_force(
                f_old, f_new, f_post, cv, solid=solid
            )
            fx = float(force.force_on_body[0].item())
            ct = fx / force_denominator
            samples.append([step, ct, fx])
        f = f_new
        completed_steps = step
        if step % max(1, args.steps // 8) == 0:
            recent = [row[1] for row in samples[-20:]]
            print(
                json.dumps({
                    "event": "X255_PROGRESS", "lattice": lat["name"],
                    "step": step, "requested": args.steps,
                    "samples": len(samples),
                    "recent_ct_mean": float(np.mean(recent)) if recent else None,
                    "elapsed_s": time.perf_counter() - started,
                }),
                flush=True,
            )

    ct_values = [float(row[1]) for row in samples]
    block_size = max(1, int(math.ceil(flow_through_steps / sample_interval)))
    stationarity = assess_force_stationarity(
        ct_values, block_size=block_size, minimum_blocks=8
    )
    stationary = bool(
        stationarity.finite
        and stationarity.sufficiently_sampled
        and stationarity.half_mean_drift_pct <= 2.0
        and stationarity.linear_trend_pct <= 1.0
        and stationarity.confidence95_half_width_pct <= 1.0
    )
    wall_seconds = time.perf_counter() - started
    result = {
        "schema": "suboff-x255-lattice-run/v1",
        "run_id": args.run_id,
        "created_utc": _utc_now(),
        "runner_sha256": _sha256(Path(__file__)),
        "status": "ok",
        "parameters": {
            "lattice": lat["name"],
            "collision": "BGK",
            "wall_treatment": "half-way bounce-back",
            "dtype": "float32",
            "Re": re,
            "Ma": ma,
            "u_in_lat": u_in,
            "L_lat": length,
            "D_lat": 2.0 * radius,
            "nu_lat": nu_lat,
            "tau": tau,
            "threads": args.threads,
            "nx": nx, "ny": ny, "nz": nz,
            "cells_total": nx * ny * nz,
            "hull_center": [cx, cy, cz],
            "domain_scaling": [args.domain_x_l, args.domain_y_l, args.domain_y_l],
            "flow_through_steps": flow_through_steps,
            "warmup_steps": warmup_steps,
            "warmup_flowthroughs": warmup_steps / flow_through_steps,
            "sample_interval": sample_interval,
            "requested_steps": args.steps,
            "completed_steps": completed_steps,
            "analytic_wetted_area_lu2": float(analytic_area),
            "voxel_solid_cells": int(solid.sum().item()),
        },
        "result": {
            "n_samples": len(samples),
            "ct_mean": float(np.mean(ct_values)) if ct_values else None,
            "ct_first_half_mean": (
                float(np.mean(ct_values[: len(ct_values) // 2]))
                if len(ct_values) >= 2 else None
            ),
            "ct_second_half_mean": (
                float(np.mean(ct_values[len(ct_values) // 2:]))
                if len(ct_values) >= 2 else None
            ),
            "ct_min": float(np.min(ct_values)) if ct_values else None,
            "ct_max": float(np.max(ct_values)) if ct_values else None,
            "force_on_body_x_mean": (
                float(np.mean([row[2] for row in samples])) if samples else None
            ),
            "stationary": stationary,
            "stationarity": {
                "finite": bool(stationarity.finite),
                "sufficiently_sampled": bool(stationarity.sufficiently_sampled),
                "half_mean_drift_pct": (
                    float(stationarity.half_mean_drift_pct)
                    if stationarity.half_mean_drift_pct is not None else None
                ),
                "linear_trend_pct": (
                    float(stationarity.linear_trend_pct)
                    if stationarity.linear_trend_pct is not None else None
                ),
                "confidence95_half_width_pct": (
                    float(stationarity.confidence95_half_width_pct)
                    if stationarity.confidence95_half_width_pct is not None else None
                ),
            },
            "wall_s": wall_seconds,
            "s_per_step": wall_seconds / max(1, completed_steps),
        },
        "samples": samples,
    }
    return _json_safe(result)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lattice", choices=["d3q19", "d3q27"], required=True)
    p.add_argument("--L", type=float, required=True, help="hull length in lattice cells")
    p.add_argument("--re", type=float, default=1000.0)
    p.add_argument("--ma", type=float, default=0.06)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--warmup-frac", type=float, default=0.25)
    p.add_argument("--sample-interval", type=int, default=5)
    p.add_argument("--domain-x-l", type=float, default=6.0)
    p.add_argument("--domain-y-l", type=float, default=2.1)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--run-id", default="x255")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    result = run_case(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    print(json.dumps({
        "event": "X255_DONE", "run_id": args.run_id,
        "lattice": result["parameters"]["lattice"],
        "ct_mean": result["result"]["ct_mean"],
        "stationary": result["result"]["stationary"],
        "wall_s": result["result"]["wall_s"],
        "out": str(out),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
