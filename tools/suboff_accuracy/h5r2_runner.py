#!/usr/bin/env python3
"""H5-r2 SUBOFF stair-step versus Bouzidi wall-treatment runner.

The runner is deliberately self-contained: it uses the repository's D3Q19
BGK, streaming, analytic SUBOFF mask, analytic BFL distance field, control
volume force observer, and stationarity assessor.  It writes one structured
JSON result per invocation and never treats log text as the result source.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tensorlbm.interpolated_bc_suboff import compute_q_suboff
from tensorlbm.control_volume_force import observe_control_volume_force
from tensorlbm.d3q19 import C, OPPOSITE, equilibrium3d, macroscopic3d
from tensorlbm.force_convergence import assess_force_stationarity
from tensorlbm import gemm_step as _gs
from tensorlbm.suboff_cad import (
    SuboffConfig,
    SuboffHullType,
    build_suboff_mask,
    suboff_analytic_wetted_area,
    suboff_statistics,
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stream_into(f: torch.Tensor, out: torch.Tensor) -> None:
    """Correct periodic D3Q19 pull streaming into *out*."""
    out[0].copy_(f[0])
    for q in range(1, 19):
        sx, sy, sz = (int(value) for value in C[q].tolist())
        out[q].copy_(torch.roll(f[q], shifts=(sz, sy, sx), dims=(0, 1, 2)))


def _collision_workspace(f: torch.Tensor, kernels) -> dict[str, torch.Tensor]:
    cells = f.shape[1] * f.shape[2] * f.shape[3]
    return {
        "rho_j": torch.empty((4, cells), dtype=f.dtype, device=f.device),
        "k": torch.empty((6, cells), dtype=f.dtype, device=f.device),
        "packed": torch.empty((29, cells), dtype=f.dtype, device=f.device),
        "f_col": torch.empty((19, cells), dtype=f.dtype, device=f.device),
    }


def _collide_bgk_gemm_inplace(f: torch.Tensor, kernels, workspace: dict[str, torch.Tensor]) -> None:
    """Allocation-free packed-GEMM BGK collision with preallocated outputs."""
    flat = f.view(19, -1)
    rho_j = workspace["rho_j"]
    k = workspace["k"]
    packed = workspace["packed"]
    f_col = workspace["f_col"]
    torch.mm(kernels.P, flat, out=rho_j)
    jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
    torch.mul(jx, jx, out=k[0])
    torch.mul(jy, jy, out=k[1])
    torch.mul(jz, jz, out=k[2])
    torch.mul(jx, jy, out=k[3])
    torch.mul(jx, jz, out=k[4])
    torch.mul(jy, jz, out=k[5])
    k.div_(rho_j[0].unsqueeze(0))
    packed[:19].copy_(flat)
    packed[19:23].copy_(rho_j)
    packed[23:29].copy_(k)
    torch.mm(kernels.M, packed, out=f_col)
    f.copy_(f_col.view_as(f))


def _far_field_inplace(f: torch.Tensor, feq: torch.Tensor) -> None:
    """In-place equivalent of the legacy all-lateral far-field boundary."""
    f[:, :, :, 0] = feq[:, None, None]
    f[:, :, :, -1] = f[:, :, :, -2]
    f[:, :, 0, :] = feq[:, None, None]
    f[:, :, -1, :] = feq[:, None, None]
    f[:, 0, :, :] = feq[:, None, None]
    f[:, -1, :, :] = feq[:, None, None]


def _solid_bounce_back_inplace(f: torch.Tensor, solid_flat: torch.Tensor) -> None:
    """Half-way bounce-back using a compact copy of solid populations only."""
    flat = f.view(19, -1)
    values = flat[:, solid_flat].clone()
    for q in range(19):
        flat[int(OPPOSITE[q]), solid_flat] = values[q]


def _sparse_bfl_links(
    nx: int,
    ny: int,
    nz: int,
    cx: float,
    cy: float,
    cz: float,
    length: float,
    solid: torch.Tensor,
    device: torch.device,
    symmetry_z0: bool = False,
) -> tuple[list[dict], dict]:
    """Compute analytic SUBOFF BFL q values and retain boundary links only."""
    mask, q_field = compute_q_suboff(
        nx,
        ny,
        nz,
        cx,
        cy,
        cz,
        length,
        device=device,
        solid_mask=solid,
    )
    links: list[dict] = []
    q_min = math.inf
    q_max = -math.inf
    q_sum = 0.0
    q_linear = 0
    for q in range(1, 19):
        idx = mask[q].nonzero(as_tuple=False)
        if idx.shape[0] == 0:
            continue
        # The analytic q preprocessing uses periodic neighbour rolls.  Links
        # on far-field faces are therefore spurious and must be left to the
        # far-field boundary condition rather than BFL.
        keep = ~(
            (idx[:, 2] == 0) | (idx[:, 2] == nx - 1)
            | (idx[:, 1] == 0) | (idx[:, 1] == ny - 1)
            | (idx[:, 0] == nz - 1)
        )
        if symmetry_z0:
            keep &= ~((idx[:, 0] == 0) & (int(C[q, 2]) < 0))
        idx = idx[keep]
        if idx.shape[0] == 0:
            continue
        q_values = q_field[q, idx[:, 0], idx[:, 1], idx[:, 2]].float()
        dcx, dcy, dcz = (int(v) for v in C[q].tolist())
        upstream = idx.clone()
        upstream[:, 0] -= dcz
        upstream[:, 1] -= dcy
        upstream[:, 2] -= dcx
        valid = ~(
            (upstream < 0).any(dim=1)
            | (upstream[:, 0] >= nz)
            | (upstream[:, 1] >= ny)
            | (upstream[:, 2] >= nx)
        )
        idx = idx[valid]
        upstream = upstream[valid]
        q_values = q_values[valid]
        if idx.shape[0] == 0:
            continue
        links.append(
            {
                "direction": q,
                "opposite": int(OPPOSITE[q]),
                "idx": idx,
                "flat_idx": (idx[:, 0] * ny + idx[:, 1]) * nx + idx[:, 2],
                "upstream_flat_idx": (
                    (upstream[:, 0] * ny + upstream[:, 1]) * nx + upstream[:, 2]
                ),
                "q": q_values,
            }
        )
        q_min = min(q_min, float(q_values.min().item()))
        q_max = max(q_max, float(q_values.max().item()))
        q_sum += float(q_values.sum().item())
        q_linear += int((q_values < 0.5).sum().item())
    count = sum(link["idx"].shape[0] for link in links)
    diagnostics = {
        "boundary_link_count": count,
        "q_min": q_min if links else None,
        "q_max": q_max if links else None,
        "q_mean": q_sum / count if count else None,
        "q_linear_fraction": q_linear / count if count else None,
        "q_method": "analytic SUBOFF surface bisection",
    }
    return links, diagnostics


def _apply_sparse_bfl_inplace(
    f_new: torch.Tensor,
    f_prev: torch.Tensor,
    links: Iterable[dict],
) -> None:
    """Apply Bouzidi interpolation without cloning full population fields."""
    prev_flat = f_prev.view(19, -1)
    new_flat = f_new.view(19, -1)
    for link in links:
        q = link["q"]
        idx = link["flat_idx"]
        upstream_idx = link["upstream_flat_idx"]
        direction = link["direction"]
        opposite = link["opposite"]
        f_d = prev_flat[direction, idx]
        f_d_upstream = prev_flat[direction, upstream_idx]
        f_opp = prev_flat[opposite, idx]
        linear = q < 0.5
        safe_q = q.clamp_min(1.0e-12)
        f_linear = 2.0 * q * f_d + (1.0 - 2.0 * q) * f_d_upstream
        f_quadratic = f_d / (2.0 * safe_q) + (2.0 * safe_q - 1.0) / (2.0 * safe_q) * f_opp
        new_flat[opposite, idx] = torch.where(linear, f_linear, f_quadratic)


def _control_volume_crop(
    shape: tuple[int, int, int],
    cx: float,
    cy: float,
    cz: float,
    length: float,
    solid: torch.Tensor,
) -> tuple[tuple[slice, slice, slice], torch.Tensor, torch.Tensor, dict]:
    nz, ny, nx = shape
    margin = max(2, int(round(0.08 * length)))
    radius = SuboffConfig().r_over_l * length
    x0 = int(math.floor(cx - length / 2.0)) - margin
    x1 = int(math.ceil(cx + length / 2.0)) + margin + 1
    cross_half = int(math.ceil(radius)) + margin + 1
    cy_i = int(round(cy))
    cz_i = int(round(cz))
    y0 = cy_i - cross_half + 1
    y1 = cy_i + cross_half
    z0 = cz_i - cross_half + 1
    z1 = cz_i + cross_half
    if not (0 < x0 < x1 < nx - 1 and 0 < y0 < y1 < ny - 1 and 0 < z0 < z1 < nz - 1):
        raise ValueError("control volume is not strictly interior")
    crop = (slice(z0 - 1, z1 + 1), slice(y0 - 1, y1 + 1), slice(x0 - 1, x1 + 1))
    cv_local = torch.zeros(
        (z1 - z0 + 2, y1 - y0 + 2, x1 - x0 + 2), dtype=torch.bool, device=solid.device
    )
    cv_local[1:-1, 1:-1, 1:-1] = True
    bounds = {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "z0": z0, "z1": z1}
    return crop, cv_local, solid[crop], bounds


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def run_case(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    length = float(args.L)
    re = float(args.re)
    ma = float(args.ma)
    u_in = ma / math.sqrt(3.0)
    nu_lat = u_in * length / re
    tau = 3.0 * nu_lat + 0.5
    if not tau > 0.5:
        raise ValueError("tau must exceed 0.5")

    half_domain = bool(args.half_domain)
    if half_domain and args.backend != "c":
        raise ValueError("half-domain symmetry currently requires the C backend")
    nx = int(round(args.domain_x_l * length))
    # Odd cross-grid counts put the hull centre on a cell and make the two
    # lateral directions exactly symmetric.  This is required for the
    # half-domain symmetry arm to be equivalent to the full-domain arm.
    ny = 2 * int(round(args.domain_y_l * length / 2.0)) + 1
    nz_full = 2 * int(round(args.domain_z_l * length / 2.0)) + 1
    nz = (nz_full + 1) // 2 if half_domain else nz_full
    cx = 0.40 * nx
    cy = float(ny // 2)
    cz = 0.0 if half_domain else float(nz // 2)
    config = SuboffConfig()
    radius = config.r_over_l * length

    solid, geometry_stats = build_suboff_mask(
        SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=cx,
        cy=cy,
        cz=cz,
        length=length,
        config=config,
        device="cpu",
    )
    solid = solid.to(device)
    solid_flat = solid.view(-1).nonzero(as_tuple=False).flatten()
    analytic_area = suboff_analytic_wetted_area(length, config=config)
    analytic_stats = suboff_statistics(SuboffHullType.BARE_HULL, length, radius, config)
    if half_domain:
        voxel_volume = 2.0 * float(solid.sum().item()) - float(solid[0].sum().item())
    else:
        voxel_volume = float(solid.sum().item())
    voxel_cb = voxel_volume / (length * math.pi * radius * radius)
    analytic_cb = float(analytic_stats["prismatic_coefficient"])

    links = []
    bfl_diagnostics = None
    if args.wall == "bfl":
        links, bfl_diagnostics = _sparse_bfl_links(
            nx, ny, nz, cx, cy, cz, length, solid, device, symmetry_z0=half_domain
        )

    if half_domain:
        margin = max(2, int(round(0.08 * length)))
        cv_bounds = {
            "x0": int(math.floor(cx - length / 2.0)) - margin,
            "x1": int(math.ceil(cx + length / 2.0)) + margin + 1,
            "y0": int(round(cy)) - (int(math.ceil(radius)) + margin + 1) + 1,
            "y1": int(round(cy)) + (int(math.ceil(radius)) + margin + 1),
            "z0": 0,
            "z1": int(math.ceil(radius)) + margin + 1,
        }
        crop = None
        cv_local = None
        solid_local = None
        population_crop = None
    else:
        crop, cv_local, solid_local, cv_bounds = _control_volume_crop(
            (nz, ny, nx), cx, cy, cz, length, solid
        )
        population_crop = (slice(None),) + crop

    rho0 = torch.ones((nz, ny, nx), dtype=torch.float32, device=device)
    ux0 = torch.full((nz, ny, nx), u_in, dtype=torch.float32, device=device)
    zero = torch.zeros_like(rho0)
    f = equilibrium3d(rho0, ux0, zero, zero)
    feq_rest = equilibrium3d(
        torch.ones((1, 1, 1), dtype=torch.float32, device=device),
        torch.zeros((1, 1, 1), dtype=torch.float32, device=device),
        torch.zeros((1, 1, 1), dtype=torch.float32, device=device),
        torch.zeros((1, 1, 1), dtype=torch.float32, device=device),
    ).view(19)
    f.view(19, -1)[:, solid_flat] = feq_rest[:, None]
    feq_far = equilibrium3d(
        torch.ones((1, 1, 1), dtype=torch.float32, device=device),
        torch.full((1, 1, 1), u_in, dtype=torch.float32, device=device),
        torch.zeros((1, 1, 1), dtype=torch.float32, device=device),
        torch.zeros((1, 1, 1), dtype=torch.float32, device=device),
    ).view(19)

    initial_mass = float(f.sum().item())

    flow_through_steps = nx / u_in
    sample_interval = int(args.sample_interval)
    block_size = max(1, int(math.ceil(flow_through_steps / sample_interval)))
    if args.smoke_steps is not None:
        warmup_steps = min(10, max(0, args.smoke_steps // 4))
        requested_steps = int(args.smoke_steps)
        sample_steps = max(0, requested_steps - warmup_steps)
    else:
        warmup_steps = int(math.ceil(args.warmup_flowthroughs * flow_through_steps))
        sample_steps = int(math.ceil(args.sample_flowthroughs * flow_through_steps))
        # Rounding a flow-through block up to whole sampling intervals can
        # otherwise leave only seven complete blocks in an eight-FTT window.
        while sample_steps // sample_interval // block_size < 8:
            sample_steps += sample_interval
        requested_steps = warmup_steps + sample_steps
    expected_blocks = sample_steps // sample_interval // block_size

    dynamic_pressure = 0.5 * u_in * u_in
    force_denominator = dynamic_pressure * analytic_area
    samples: list[list[float | int]] = []
    completed_steps = 0
    termination_reason = "completed"
    mass_before_correction = None
    backend_sha256 = None
    if args.backend == "c":
        from tools.suboff_accuracy.h5r2_cbackend import run_c_backend

        c_result = run_c_backend(
            nx=nx,
            ny=ny,
            nz=nz,
            steps=requested_steps,
            warmup=warmup_steps,
            sample_interval=sample_interval,
            u_in=u_in,
            tau=tau,
            force_denominator=force_denominator,
            solid=solid.detach().cpu().numpy(),
            initial_f=None,
            solid_idx=solid_flat.detach().cpu().numpy(),
            links=links,
            wall=args.wall,
            symmetry_z0=half_domain,
            force_scale=1.0,
            cv_bounds=cv_bounds,
            wall_budget=args.wall_budget,
        )
        f = torch.from_numpy(c_result["final_f"])
        samples = c_result["samples"]
        completed_steps = c_result["completed_steps"]
        termination_reason = c_result["termination_reason"]
        backend_sha256 = c_result["backend_sha256"]
    else:
        kernels = _gs.kernels(tau, dtype=torch.float32, device=device)
        collision_workspace = _collision_workspace(f, kernels)
        f_stream = torch.empty_like(f)
        f_old = torch.empty_like(f)
        loop_started = time.perf_counter()
        for step in range(1, requested_steps + 1):
            if args.wall_budget > 0 and time.perf_counter() - loop_started >= args.wall_budget:
                termination_reason = "wall_budget"
                break
            is_sample = step > warmup_steps and (step - warmup_steps - 1) % sample_interval == 0
            if is_sample:
                f_old.copy_(f)
            f.view(19, -1)[:, solid_flat] = feq_rest[:, None]
            _collide_bgk_gemm_inplace(f, kernels, collision_workspace)
            _stream_into(f, f_stream)
            _far_field_inplace(f_stream, feq_far)
            if args.wall == "bfl":
                _apply_sparse_bfl_inplace(f_stream, f, links)
            else:
                _solid_bounce_back_inplace(f_stream, solid_flat)
            if is_sample:
                force = observe_control_volume_force(
                    f_old[population_crop],
                    f_stream[population_crop],
                    f[population_crop],
                    cv_local,
                    solid=solid_local,
                )
                fx = float(force.force_on_body[0].item())
                ct = fx / force_denominator
                samples.append([step, ct, fx])
            if step % 200 == 0:
                mass_before_correction = float(f_stream.sum().item())
                f_stream.mul_(initial_mass / mass_before_correction)
            f, f_stream = f_stream, f
            completed_steps = step
            if step % 500 == 0 or step == requested_steps:
                recent = np.asarray([row[1] for row in samples[-50:]], dtype=np.float64)
                recent_mean = float(recent.mean()) if recent.size else None
                print(
                    json.dumps(
                        {
                            "event": "H5R2_PROGRESS",
                            "step": step,
                            "requested_steps": requested_steps,
                            "samples": len(samples),
                            "recent_ct_mean": recent_mean,
                            "elapsed_s": time.perf_counter() - loop_started,
                        }
                    ),
                    flush=True,
                )

    ct_values = [float(row[1]) for row in samples]
    stationarity = assess_force_stationarity(
        ct_values,
        block_size=block_size,
        minimum_blocks=8,
    )
    stationary = bool(
        stationarity.finite
        and stationarity.sufficiently_sampled
        and stationarity.half_mean_drift_pct <= 2.0
        and stationarity.linear_trend_pct <= 1.0
        and stationarity.confidence95_half_width_pct <= 1.0
    )
    final_mass = float(f.sum().item())
    rho, ux, uy, uz = macroscopic3d(f)
    u_mag = torch.sqrt(ux * ux + uy * uy + uz * uz)
    plane = int(round(cz))
    field_slice = {
        "plane": "z=midplane",
        "shape": [ny, nx],
        "ux": ux[plane].cpu().tolist(),
        "u_mag": u_mag[plane].cpu().tolist(),
        "solid": solid[plane].cpu().tolist(),
    }

    wall_seconds = time.perf_counter() - started
    result = {
        "schema": "suboff-h5r2-run/v1",
        "run_id": args.run_id,
        "created_utc": _utc_now(),
        "source_commit": args.source_commit,
        "runner_sha256": _sha256(Path(__file__)),
        "status": "ok" if termination_reason == "completed" else "partial",
        "termination_reason": termination_reason,
        "parameters": {
            "Re": re,
            "Ma": ma,
            "u_in_lat": u_in,
            "L_lat": length,
            "D_lat": 2.0 * radius,
            "B_lat": 2.0 * radius,
            "L_over_D": length / (2.0 * radius),
            "nu_lat": nu_lat,
            "tau": tau,
            "lattice": "D3Q19",
            "collision": "BGK",
            "wall_treatment": args.wall,
            "dtype": "float32",
            "backend": args.backend,
            "threads": args.threads,
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "cells_total": nx * ny * nz,
            "hull_center": [cx, cy, cz],
            "domain_lengths_lat": [nx, ny, nz],
            "domain_scaling": [args.domain_x_l, args.domain_y_l, args.domain_z_l / (2.0 if half_domain else 1.0)],
            "physical_domain_scaling": [args.domain_x_l, args.domain_y_l, args.domain_z_l],
            "grid_parity": "odd cross-grid centered on hull",
            "half_domain_symmetry": half_domain,
            "flow_through_steps": flow_through_steps,
            "warmup_steps": warmup_steps,
            "warmup_flowthroughs": warmup_steps / flow_through_steps,
            "sample_steps": sample_steps,
            "sample_flowthroughs": sample_steps / flow_through_steps,
            "sample_interval": sample_interval,
            "stationarity_block_samples": block_size,
            "expected_stationarity_blocks": expected_blocks,
            "requested_steps": requested_steps,
            "completed_steps": completed_steps,
            "wall_budget_s": args.wall_budget,
            "smoke_steps": args.smoke_steps,
        },
        "geometry": {
            "analytic": analytic_stats,
            "analytic_wetted_area_lu2": analytic_area,
            "voxel_solid_cells": int(solid.sum().item()),
            "voxel_prismatic_coefficient": voxel_cb,
            "analytic_prismatic_coefficient": analytic_cb,
            "voxel_cb_relative_difference_pct": abs(voxel_cb - analytic_cb) / analytic_cb * 100.0,
            "geometry_validation": {
                "L_matches_request": True,
                "B_equals_D": True,
                "L_over_D_matches_analytic": abs(length / (2.0 * radius) - analytic_stats["L_D_ratio"]) < 0.01,
                "voxel_cb_within_3pct": abs(voxel_cb - analytic_cb) / analytic_cb <= 0.03,
            },
            "bfl": bfl_diagnostics,
        },
        "ct_normalization": "C_T = F_x / (0.5 * rho0 * u_in^2 * S_analytic)",
        "force": {
            "quantity": "total x force from interior control volume",
            "control_volume_bounds_half_open": cv_bounds,
            "control_volume_margin_lat": max(2, int(round(0.08 * length))),
            "dynamic_pressure_lat": dynamic_pressure,
            "wetted_area_lu2": analytic_area,
            "normalization": "0.5 * rho0 * u_in^2 * S_analytic",
            "normalization_denominator": force_denominator,
            "C_T": float(np.mean(ct_values)) if ct_values else None,
            "C_T_sample_std": float(np.std(ct_values, ddof=1)) if len(ct_values) > 1 else None,
            "C_T_ref": None,
            "relative_error_to_reference": None,
            "reference_note": "No experimental reference is used at this Reynolds number; report absolute C_T and the stair/BFL difference only.",
        },
        "stationarity": {
            **stationarity.to_dict(),
            "stationary": stationary,
            "criterion": "finite, >=8 complete flow-through blocks, half-window drift <=2%, linear trend <=1%, Student-t 95% half-width <=1%",
            "warmup_flowthroughs": warmup_steps / flow_through_steps,
            "half_window_mean_difference_pct": stationarity.half_mean_drift_pct,
            "ci95_half_width_pct": stationarity.confidence95_half_width_pct,
        },
        "conservation": {
            "initial_mass": initial_mass,
            "final_mass": final_mass,
            "mass_drift_pct": abs(final_mass - initial_mass) / initial_mass * 100.0,
            "last_pre_correction_mass": mass_before_correction,
        },
        "performance": {
            "wall_seconds": wall_seconds,
            "s_per_step": wall_seconds / completed_steps if completed_steps else None,
            "cell_steps": completed_steps * nx * ny * nz,
        },
        "samples": samples,
        "field_slice": field_slice,
        "environment": {
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "backend_sha256": backend_sha256,
        },
    }
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--re", type=float, required=True)
    parser.add_argument("--ma", type=float, default=0.1)
    parser.add_argument("--L", type=float, required=True)
    parser.add_argument("--wall", choices=("stair", "bfl"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--backend", choices=("python", "c"), default="c")
    parser.add_argument("--half-domain", action="store_true")
    parser.add_argument("--domain-x-l", type=float, default=3.0)
    parser.add_argument("--domain-y-l", type=float, default=0.8)
    parser.add_argument("--domain-z-l", type=float, default=0.8)
    parser.add_argument("--warmup-flowthroughs", type=float, default=2.0)
    parser.add_argument("--sample-flowthroughs", type=float, default=8.0)
    parser.add_argument("--sample-interval", type=int, default=20)
    parser.add_argument("--wall-budget", type=float, default=3300.0)
    parser.add_argument("--smoke-steps", type=int)
    parser.add_argument("--source-commit", default="unknown")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.threads < 1 or args.sample_interval < 1:
        raise SystemExit("threads and sample-interval must be positive")
    try:
        result = run_case(args)
    except Exception as exc:  # keep evidence typed; never print exception text
        failure = {
            "schema": "suboff-h5r2-run/v1",
            "run_id": args.run_id,
            "created_utc": _utc_now(),
            "source_commit": args.source_commit,
            "status": "failed",
            "error_type": type(exc).__name__,
            "parameters": {
                "Re": args.re,
                "Ma": args.ma,
                "L_lat": args.L,
                "wall_treatment": args.wall,
            },
        }
        _write_json(args.out, failure)
        print(json.dumps({"event": "H5R2_FAILED", "error_type": type(exc).__name__}), flush=True)
        return 1
    _write_json(args.out, result)
    print(
        json.dumps(
            {
                "event": "H5R2_RESULT",
                "run_id": args.run_id,
                "out": str(args.out),
                "C_T": result["force"]["C_T"],
                "stationary": result["stationarity"]["stationary"],
                "completed_steps": result["parameters"]["completed_steps"],
                "wall_seconds": result["performance"]["wall_seconds"],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
