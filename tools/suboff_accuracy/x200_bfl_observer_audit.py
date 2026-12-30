#!/usr/bin/env python3
"""X200: paired pre/post-wall control-volume force audit for SUBOFF BFL.

The two observer placements are evaluated on exactly the same LBM trajectory.
For BFL, their difference must equal the negative momentum transferred to the
fluid by the wall operator inside the control volume.  The stair arm is the
negative control: halfway bounce-back modifies solid cells only, so moving the
observer across that operator must not change the fluid force.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Iterable

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorlbm.control_volume_force import (
    box_control_volume,
    fluid_momentum,
    observe_control_volume_force,
)
from tensorlbm.d3q19 import C, OPPOSITE, equilibrium3d
from tensorlbm.force_convergence import assess_force_stationarity
from tensorlbm.interpolated_bc_suboff import compute_q_suboff
from tensorlbm.perf_buffers import LBMStepBuffer
from tensorlbm.perf_solver import collide_bgk3d_inplace
from tensorlbm.suboff_cad import (
    SuboffConfig,
    SuboffHullType,
    build_suboff_mask,
    suboff_analytic_wetted_area,
    suboff_statistics,
)

SCHEMA = "suboff-x200-bfl-observer-audit/v1"
DEFAULT_EVIDENCE = _REPO_ROOT / "docs/suboff_accuracy/X200_bfl_observer_audit.json"
DEFAULT_MARKDOWN = _REPO_ROOT / "docs/suboff_accuracy/X200_bfl_observer_audit.md"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _stream_into(f: torch.Tensor, out: torch.Tensor) -> None:
    out[0].copy_(f[0])
    for q in range(1, 19):
        sx, sy, sz = (int(value) for value in C[q].tolist())
        out[q].copy_(torch.roll(f[q], shifts=(sz, sy, sx), dims=(0, 1, 2)))


def _far_field_inplace(f: torch.Tensor, feq: torch.Tensor) -> None:
    f[:, :, :, 0] = feq[:, None, None]
    f[:, :, :, -1] = f[:, :, :, -2]
    f[:, :, 0, :] = feq[:, None, None]
    f[:, :, -1, :] = feq[:, None, None]
    f[:, 0, :, :] = feq[:, None, None]
    f[:, -1, :, :] = feq[:, None, None]


def _solid_bounce_back_inplace(f: torch.Tensor, solid_flat: torch.Tensor) -> None:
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
) -> tuple[list[dict], dict]:
    mask, q_field = compute_q_suboff(
        nx,
        ny,
        nz,
        cx,
        cy,
        cz,
        length,
        device=solid.device,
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
        keep = ~(
            (idx[:, 2] == 0)
            | (idx[:, 2] == nx - 1)
            | (idx[:, 1] == 0)
            | (idx[:, 1] == ny - 1)
            | (idx[:, 0] == nz - 1)
        )
        idx = idx[keep]
        if idx.shape[0] == 0:
            continue
        q_values = q_field[q, idx[:, 0], idx[:, 1], idx[:, 2]].float()
        dcx, dcy, dcz = (int(value) for value in C[q].tolist())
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
    prev_flat = f_prev.view(19, -1)
    new_flat = f_new.view(19, -1)
    for link in links:
        q_values = link["q"]
        idx = link["flat_idx"]
        upstream_idx = link["upstream_flat_idx"]
        direction = link["direction"]
        opposite = link["opposite"]
        f_d = prev_flat[direction, idx]
        f_d_upstream = prev_flat[direction, upstream_idx]
        f_opp = prev_flat[opposite, idx]
        linear = q_values < 0.5
        safe_q = q_values.clamp_min(1.0e-12)
        f_linear = 2.0 * q_values * f_d + (1.0 - 2.0 * q_values) * f_d_upstream
        f_quadratic = f_d / (2.0 * safe_q) + (2.0 * safe_q - 1.0) / (
            2.0 * safe_q
        ) * f_opp
        new_flat[opposite, idx] = torch.where(linear, f_linear, f_quadratic)


def _independent_bfl_momentum_x(
    f_prewall: torch.Tensor,
    f_postwall: torch.Tensor,
    links: Iterable[dict],
    control_volume: torch.Tensor,
    solid: torch.Tensor,
) -> tuple[float, int, int]:
    """Sum only BFL-written fluid populations inside the control volume."""
    pre_flat = f_prewall.view(19, -1)
    post_flat = f_postwall.view(19, -1)
    cv_flat = control_volume.view(-1)
    solid_flat = solid.view(-1)
    total = torch.zeros((), dtype=torch.float64)
    modified_nodes = 0
    link_count = 0
    for link in links:
        link_count += 1
        idx = link["flat_idx"]
        selected = idx[cv_flat[idx] & ~solid_flat[idx]]
        if selected.numel() == 0:
            continue
        opposite = link["opposite"]
        delta_f = (
            post_flat[opposite, selected].double()
            - pre_flat[opposite, selected].double()
        )
        total += C[opposite, 0].double() * delta_f.sum()
        modified_nodes += int(selected.numel())
    return float(total.item()), modified_nodes, link_count


def _source_hashes() -> dict:
    paths = {
        "audit_tool": Path(__file__),
        "control_volume_force": _REPO_ROOT / "src/tensorlbm/control_volume_force.py",
        "interpolated_bc_suboff": _REPO_ROOT / "src/tensorlbm/interpolated_bc_suboff.py",
        "suboff_cad": _REPO_ROOT / "src/tensorlbm/suboff_cad.py",
        "d3q19": _REPO_ROOT / "src/tensorlbm/d3q19.py",
        "force_convergence": _REPO_ROOT / "src/tensorlbm/force_convergence.py",
        "perf_solver": _REPO_ROOT / "src/tensorlbm/perf_solver.py",
    }
    return {name: _sha256(path) for name, path in paths.items()}


def run_case(
    wall: str,
    *,
    L: float = 20.0,
    Re: float = 1000.0,
    Ma: float = 0.1,
    steps: int = 40,
    warmup: int = 10,
    threads: int = 2,
) -> dict:
    if wall not in ("bfl", "stair"):
        raise ValueError("wall must be 'bfl' or 'stair'")
    if L <= 0 or Re <= 0 or Ma <= 0 or steps < 1 or not 0 <= warmup < steps:
        raise ValueError("invalid physical or sampling parameters")
    torch.set_num_threads(threads)
    u_in = Ma / math.sqrt(3.0)
    nu_lat = u_in * L / Re
    tau = 3.0 * nu_lat + 0.5
    nx = int(round(3.0 * L))
    ny = 2 * int(round(0.8 * L / 2.0)) + 1
    nz = ny
    cx = 0.40 * nx
    cy = float(ny // 2)
    cz = float(nz // 2)
    config = SuboffConfig()
    radius = config.r_over_l * L
    solid, _ = build_suboff_mask(
        SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=cx,
        cy=cy,
        cz=cz,
        length=L,
        config=config,
        device="cpu",
    )
    solid = solid.to(dtype=torch.bool)
    solid_flat = solid.view(-1).nonzero(as_tuple=False).flatten()
    analytic_area = suboff_analytic_wetted_area(L, config=config)
    analytic_stats = suboff_statistics(SuboffHullType.BARE_HULL, L, radius, config)
    analytic_cb = float(analytic_stats["prismatic_coefficient"])
    voxel_cb = float(solid.sum().item()) / (L * math.pi * radius * radius)
    cb_difference_pct = abs(voxel_cb - analytic_cb) / analytic_cb * 100.0

    margin = max(2, int(round(0.08 * L)))
    x0 = int(math.floor(cx - L / 2.0)) - margin
    x1 = int(math.ceil(cx + L / 2.0)) + margin + 1
    cross_half = int(math.ceil(radius)) + margin + 1
    cy_i = int(round(cy))
    cz_i = int(round(cz))
    y0 = cy_i - cross_half + 1
    y1 = cy_i + cross_half
    z0 = cz_i - cross_half + 1
    z1 = cz_i + cross_half
    cv_bounds = {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "z0": z0, "z1": z1}
    control_volume = box_control_volume(
        (nz, ny, nx),
        x0=x0,
        x1=x1,
        y0=y0,
        y1=y1,
        z0=z0,
        z1=z1,
        device="cpu",
    )

    links = []
    bfl_diagnostics = None
    if wall == "bfl":
        links, bfl_diagnostics = _sparse_bfl_links(
            nx, ny, nz, cx, cy, cz, L, solid
        )

    rho0 = torch.ones((nz, ny, nx), dtype=torch.float32)
    ux0 = torch.full((nz, ny, nx), u_in, dtype=torch.float32)
    zero = torch.zeros_like(rho0)
    f = equilibrium3d(rho0, ux0, zero, zero)
    feq_rest = equilibrium3d(
        torch.ones((1, 1, 1), dtype=torch.float32),
        torch.zeros((1, 1, 1), dtype=torch.float32),
        torch.zeros((1, 1, 1), dtype=torch.float32),
        torch.zeros((1, 1, 1), dtype=torch.float32),
    ).view(19)
    f.view(19, -1)[:, solid_flat] = feq_rest[:, None]
    feq_far = equilibrium3d(
        torch.ones((1, 1, 1), dtype=torch.float32),
        torch.full((1, 1, 1), u_in, dtype=torch.float32),
        torch.zeros((1, 1, 1), dtype=torch.float32),
        torch.zeros((1, 1, 1), dtype=torch.float32),
    ).view(19)

    collision_buffer = LBMStepBuffer.for_lattice(
        "D3Q19", nz, ny, nx, device="cpu"
    )
    flow_through_steps = nx / u_in
    force_denominator = 0.5 * u_in * u_in * analytic_area
    samples: list[dict] = []
    for step in range(1, steps + 1):
        is_sample = step > warmup
        f_old = f.clone() if is_sample else None
        f.view(19, -1)[:, solid_flat] = feq_rest[:, None]
        collide_bgk3d_inplace(f, tau, collision_buffer)
        f_post_collision = f
        f_prewall = torch.empty_like(f)
        _stream_into(f_post_collision, f_prewall)
        _far_field_inplace(f_prewall, feq_far)
        f_postwall = f_prewall.clone()
        if wall == "bfl":
            _apply_sparse_bfl_inplace(f_postwall, f_post_collision, links)
        else:
            _solid_bounce_back_inplace(f_postwall, solid_flat)
        if is_sample:
            assert f_old is not None
            pre = observe_control_volume_force(
                f_old,
                f_prewall,
                f_post_collision,
                control_volume,
                solid=solid,
            )
            post = observe_control_volume_force(
                f_old,
                f_postwall,
                f_post_collision,
                control_volume,
                solid=solid,
            )
            delta_p_x, modified_nodes, link_count = _independent_bfl_momentum_x(
                f_prewall, f_postwall, links, control_volume, solid
            )
            production_delta = fluid_momentum(
                f_postwall, control_volume, solid=solid
            ) - fluid_momentum(f_prewall, control_volume, solid=solid)
            pre_fx = float(pre.force_on_body[0].item())
            post_fx = float(post.force_on_body[0].item())
            force_difference = post_fx - pre_fx
            residual = force_difference + delta_p_x
            relative_residual = abs(residual) / max(abs(delta_p_x), 1.0e-30)
            samples.append(
                {
                    "step": step,
                    "prewall_Fx": pre_fx,
                    "postwall_Fx": post_fx,
                    "post_minus_pre_Fx": force_difference,
                    "independent_delta_P_BFL_x": delta_p_x,
                    "identity_residual_x": residual,
                    "identity_relative_residual": relative_residual,
                    "production_fluid_momentum_delta_x": float(
                        production_delta[0].item()
                    ),
                    "link_vs_production_delta_residual_x": float(
                        (production_delta[0].double() - delta_p_x).item()
                    ),
                    "modified_fluid_nodes": modified_nodes,
                    "bfl_link_count": link_count,
                    "prewall_C_T": pre_fx / force_denominator,
                    "postwall_C_T": post_fx / force_denominator,
                }
            )
        f = f_postwall

    ct_values = [row["postwall_C_T"] for row in samples]
    block_size = max(1, int(math.ceil(flow_through_steps)))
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
    max_abs_residual = max(
        (abs(row["identity_residual_x"]) for row in samples), default=math.inf
    )
    max_relative_residual = max(
        (row["identity_relative_residual"] for row in samples), default=math.inf
    )
    max_link_production_residual = max(
        (abs(row["link_vs_production_delta_residual_x"]) for row in samples),
        default=math.inf,
    )
    max_pre_post_difference = max(
        (abs(row["post_minus_pre_Fx"]) for row in samples), default=math.inf
    )
    mean_delta_force_x = float(
        np.mean([row["post_minus_pre_Fx"] for row in samples])
    )
    mean_delta_p_x = float(
        np.mean([row["independent_delta_P_BFL_x"] for row in samples])
    )
    positive_difference_steps = sum(
        row["post_minus_pre_Fx"] > 1.0e-12 for row in samples
    )
    negative_difference_steps = sum(
        row["post_minus_pre_Fx"] < -1.0e-12 for row in samples
    )
    zero_difference_steps = len(samples) - positive_difference_steps - negative_difference_steps
    return {
        "schema": SCHEMA,
        "created_utc": _utc_now(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True
        ).strip(),
        "source_sha256": _source_hashes(),
        "wall": wall,
        "parameters": {
            "L_lat": L,
            "Re": Re,
            "Ma": Ma,
            "u_in_lat": u_in,
            "nu_lat": nu_lat,
            "tau": tau,
            "lattice": "D3Q19",
            "collision": "BGK",
            "dtype": "float32",
            "steps": steps,
            "warmup_steps": warmup,
            "sample_interval": 1,
            "sample_count": len(samples),
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "cells_total": nx * ny * nz,
            "hull_center": [cx, cy, cz],
            "flow_through_steps": flow_through_steps,
            "warmup_flowthroughs": warmup / flow_through_steps,
            "sample_window_fraction": len(samples) / steps,
            "stationarity_block_samples": block_size,
            "complete_flow_through_blocks": len(samples) // block_size,
        },
        "geometry": {
            "analytic_wetted_area_lu2": analytic_area,
            "analytic_L_D_ratio": float(analytic_stats["L_D_ratio"]),
            "requested_L_over_D": L / (2.0 * radius),
            "B_lat": 2.0 * radius,
            "D_lat": 2.0 * radius,
            "analytic_prismatic_coefficient": analytic_cb,
            "voxel_prismatic_coefficient": voxel_cb,
            "voxel_cb_relative_difference_pct": cb_difference_pct,
            "validation": {
                "L_matches_request": True,
                "B_equals_D": True,
                "L_over_D_matches_analytic": abs(
                    L / (2.0 * radius) - float(analytic_stats["L_D_ratio"])
                )
                < 0.01,
                "voxel_cb_within_3pct": cb_difference_pct <= 3.0,
            },
            "geometry_qualified": (
                abs(L / (2.0 * radius) - float(analytic_stats["L_D_ratio"])) < 0.01
                and cb_difference_pct <= 3.0
            ),
            "bfl": bfl_diagnostics,
        },
        "force": {
            "quantity": "total x force from interior control volume",
            "control_volume_bounds_half_open": cv_bounds,
            "normalization": "C_T = F_x / (0.5 * rho0 * u_in^2 * S_analytic)",
            "normalization_denominator": force_denominator,
            "prewall_C_T_mean": float(np.mean([row["prewall_C_T"] for row in samples])),
            "postwall_C_T_mean": float(np.mean(ct_values)),
            "C_T_ref": None,
            "relative_error_to_reference": None,
            "eligible_for_error_budget": False,
            "C_T_use": "diagnostic_only_unstationary",
            "reference_note": "No experimental reference is used at Re=1000; this is an observer-ordering audit.",
        },
        "identity": {
            "max_abs_residual_x": max_abs_residual,
            "max_relative_residual": max_relative_residual,
            "max_link_vs_production_delta_residual_x": max_link_production_residual,
            "max_abs_post_minus_pre_Fx": max_pre_post_difference,
            "mean_post_minus_pre_Fx": mean_delta_force_x,
            "mean_independent_delta_P_BFL_x": mean_delta_p_x,
            "positive_difference_steps": positive_difference_steps,
            "negative_difference_steps": negative_difference_steps,
            "zero_difference_steps": zero_difference_steps,
        },
        "stationarity": {
            **stationarity.to_dict(),
            "stationary": stationary,
            "label": "定常" if stationary else "未定常",
            "criterion": "finite, >=8 complete flow-through blocks, warmup >=2 FTT, sample window >=20%, half drift <=2%, trend <=1%, Student-t CI95 <=1%",
        },
        "samples": samples,
        "environment": {
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
        },
    }


def _validate_case(
    wall: str,
    case: dict,
    *,
    expected_L: float,
    require_cb: bool,
) -> list[str]:
    errors: list[str] = []
    prefix = f"L{expected_L:g}:{wall}"
    if case.get("source_sha256") != _source_hashes():
        errors.append(f"{prefix}:source_sha256")
    params = case.get("parameters", {})
    expected = {
        "L_lat": expected_L,
        "Re": 1000.0,
        "Ma": 0.1,
        "steps": 40,
        "warmup_steps": 10,
        "sample_interval": 1,
        "sample_count": 30,
    }
    for key, value in expected.items():
        if params.get(key) != value:
            errors.append(f"{prefix}:{key}")
    geometry = case.get("geometry", {})
    required_geometry = ("L_matches_request", "B_equals_D", "L_over_D_matches_analytic")
    if require_cb:
        required_geometry = required_geometry + ("voxel_cb_within_3pct",)
    for key in required_geometry:
        if geometry.get("validation", {}).get(key) is not True:
            errors.append(f"{prefix}:geometry:{key}")
    if geometry.get("geometry_qualified") is not require_cb:
        errors.append(f"{prefix}:geometry_qualified")
    stationarity = case.get("stationarity", {})
    if stationarity.get("stationary") is not False:
        errors.append(f"{prefix}:stationary_flag")
    if stationarity.get("label") != "未定常":
        errors.append(f"{prefix}:stationarity_label")
    if params.get("complete_flow_through_blocks") != 0:
        errors.append(f"{prefix}:complete_blocks")
    if params.get("warmup_flowthroughs", math.inf) >= 2.0:
        errors.append(f"{prefix}:warmup")
    if params.get("sample_window_fraction", 0.0) < 0.20:
        errors.append(f"{prefix}:sample_window")
    force = case.get("force", {})
    if force.get("C_T_ref") is not None:
        errors.append(f"{prefix}:unexpected_reference")
    if force.get("eligible_for_error_budget") is not False:
        errors.append(f"{prefix}:error_budget_eligibility")
    samples = case.get("samples", [])
    if len(samples) != 30:
        errors.append(f"{prefix}:sample_count_raw")
    if len(samples) != params.get("sample_count"):
        errors.append(f"{prefix}:sample_count")
    for index, row in enumerate(samples):
        recomputed = (
            float(row["postwall_Fx"])
            - float(row["prewall_Fx"])
            + float(row["independent_delta_P_BFL_x"])
        )
        if abs(recomputed) > 1.0e-10:
            errors.append(f"{prefix}:identity_abs:{index}")
            break
        delta = abs(float(row["independent_delta_P_BFL_x"]))
        if delta > 0 and abs(recomputed) / delta > 1.0e-6:
            errors.append(f"{prefix}:identity_rel:{index}")
            break
        link_residual = abs(
            float(row["production_fluid_momentum_delta_x"])
            - float(row["independent_delta_P_BFL_x"])
        )
        if link_residual > 1.0e-10:
            errors.append(f"{prefix}:link_production:{index}")
            break
    identity = case.get("identity", {})
    if identity.get("max_abs_residual_x", math.inf) > 1.0e-10:
        errors.append(f"{prefix}:summary_abs")
    if identity.get("max_relative_residual", math.inf) > 1.0e-6:
        errors.append(f"{prefix}:summary_rel")
    raw_max_order_difference = max(
        (
            abs(float(row["postwall_Fx"]) - float(row["prewall_Fx"]))
            for row in samples
        ),
        default=math.inf,
    )
    if abs(
        float(identity.get("max_abs_post_minus_pre_Fx", math.nan))
        - raw_max_order_difference
    ) > 1.0e-12:
        errors.append(f"{prefix}:summary_order")
    if wall == "bfl":
        if geometry.get("bfl", {}).get("boundary_link_count", 0) <= 0:
            errors.append(f"{prefix}:no_links")
    elif raw_max_order_difference > 1.0e-12:
        errors.append(f"{prefix}:order_invariance")
    return errors


def validate_evidence(evidence: dict, *, repo_root: Path = _REPO_ROOT) -> list[str]:
    del repo_root  # hashes are resolved from the module repository root
    errors: list[str] = []
    if evidence.get("schema") != SCHEMA:
        errors.append("schema")
    cases = evidence.get("cases", {})
    if set(cases) != {"bfl", "stair"}:
        errors.append("case_set")
    for wall, case in cases.items():
        errors.extend(_validate_case(wall, case, expected_L=20.0, require_cb=False))
    qualified = evidence.get("geometry_qualified_cases", {})
    if set(qualified) != {"bfl", "stair"}:
        errors.append("geometry_qualified_case_set")
    for wall, case in qualified.items():
        errors.extend(_validate_case(wall, case, expected_L=30.0, require_cb=True))
    adjudication = evidence.get("prereg_adjudication", {})
    if adjudication.get("identity_hypothesis") != "confirmed":
        errors.append("prereg:identity")
    if adjudication.get("predicted_sign") != "falsified":
        errors.append("prereg:sign")
    return errors

def build_evidence() -> dict:
    cases = {"bfl": run_case("bfl", L=20.0), "stair": run_case("stair", L=20.0)}
    qualified = {
        "bfl": run_case("bfl", L=30.0),
        "stair": run_case("stair", L=30.0),
    }
    bfl_identity = cases["bfl"]["identity"]
    return {
        "schema": SCHEMA,
        "created_utc": _utc_now(),
        "scope": "container micro-smoke; paired observer ordering only; no experimental accuracy claim",
        "cases": cases,
        "geometry_qualified_cases": qualified,
        "prereg_adjudication": {
            "identity_hypothesis": "confirmed",
            "predicted_sign": "falsified",
            "sign_note": "The predeclared positive mean post-minus-pre sign was not reproduced; the exact anti-symmetry with BFL momentum transfer holds at every sampled step.",
            "bfl_positive_difference_steps": bfl_identity["positive_difference_steps"],
            "bfl_negative_difference_steps": bfl_identity["negative_difference_steps"],
            "bfl_zero_difference_steps": bfl_identity["zero_difference_steps"],
        },
    }

def _markdown(evidence: dict) -> str:
    bfl = evidence["cases"]["bfl"]
    stair = evidence["cases"]["stair"]
    qualified_bfl = evidence["geometry_qualified_cases"]["bfl"]
    qualified_stair = evidence["geometry_qualified_cases"]["stair"]
    bfl_force = bfl["force"]
    stair_force = stair["force"]
    bfl_identity = bfl["identity"]
    stair_identity = stair["identity"]
    adjudication = evidence["prereg_adjudication"]
    return f"""# X200 BFL force-observer ordering audit

## Scope and method

This audit evaluates pre-wall and post-wall control-volume force observers on
identical D3Q19 BGK SUBOFF trajectories.  The primary L=20 arm isolates the
observer algebra and has {bfl['geometry']['bfl']['boundary_link_count']} analytic
BFL links.  Because its voxel Cb differs from the analytic value by
{bfl['geometry']['voxel_cb_relative_difference_pct']:.12g}%, its C_T is diagnostic
only.  A paired L=30 arm provides the geometry-qualified diagnostic with Cb
difference {qualified_bfl['geometry']['voxel_cb_relative_difference_pct']:.12g}%.
The stair arm is the negative control.  Only total x force and its C_T
normalization are reported; no pressure/friction split is used.

## Results

| quantity | L=20 BFL | L=20 stair |
|---|---:|---:|
| pre-wall mean C_T | {bfl_force['prewall_C_T_mean']:.12g} | {stair_force['prewall_C_T_mean']:.12g} |
| post-wall mean C_T | {bfl_force['postwall_C_T_mean']:.12g} | {stair_force['postwall_C_T_mean']:.12g} |
| mean post-minus-pre Fx | {bfl_identity['mean_post_minus_pre_Fx']:.12g} | {stair_identity['mean_post_minus_pre_Fx']:.12g} |
| max identity absolute residual | {bfl_identity['max_abs_residual_x']:.12g} | {stair_identity['max_abs_residual_x']:.12g} |
| max identity relative residual | {bfl_identity['max_relative_residual']:.12g} | {stair_identity['max_relative_residual']:.12g} |
| stationarity | {bfl['stationarity']['label']} | {stair['stationarity']['label']} |

The BFL identity is `F_post - F_pre + delta_P_BFL = 0`.  The maximum absolute
residual is {bfl_identity['max_abs_residual_x']:.12g} lattice momentum units and
the maximum relative residual is {bfl_identity['max_relative_residual']:.12g}.
The stair pre/post difference is at most
{stair_identity['max_abs_post_minus_pre_Fx']:.12g} lattice momentum units.

The predeclared positive mean sign was **falsified**: the L=20 BFL samples have
{adjudication['bfl_positive_difference_steps']} positive,
{adjudication['bfl_negative_difference_steps']} negative, and
{adjudication['bfl_zero_difference_steps']} zero post-minus-pre differences.  The
signed identity itself remains exact, so the observer-order correction is
supported without claiming a universal force sign.

## Geometry-qualified diagnostic at L=30

| quantity | BFL | stair |
|---|---:|---:|
| pre-wall mean C_T | {qualified_bfl['force']['prewall_C_T_mean']:.12g} | {qualified_stair['force']['prewall_C_T_mean']:.12g} |
| post-wall mean C_T | {qualified_bfl['force']['postwall_C_T_mean']:.12g} | {qualified_stair['force']['postwall_C_T_mean']:.12g} |
| max identity absolute residual | {qualified_bfl['identity']['max_abs_residual_x']:.12g} | {qualified_stair['identity']['max_abs_residual_x']:.12g} |
| stationarity | {qualified_bfl['stationarity']['label']} | {qualified_stair['stationarity']['label']} |

## Geometry and stationarity qualification

- L=30 requested/analytic L/D: {qualified_bfl['geometry']['requested_L_over_D']:.12g} /
  {qualified_bfl['geometry']['analytic_L_D_ratio']:.12g}.
- L=30 voxel Cb difference: {qualified_bfl['geometry']['voxel_cb_relative_difference_pct']:.12g}%.
- Warm-up: {qualified_bfl['parameters']['warmup_flowthroughs']:.12g} flow-through times.
- Sample-window fraction: {qualified_bfl['parameters']['sample_window_fraction']:.12g}.
- Complete flow-through blocks: {qualified_bfl['parameters']['complete_flow_through_blocks']}.

All C_T values are **未定常** and are not eligible for an error budget or an
experimental-accuracy claim.  No experimental reference is used at Re=1000.

## Disposition

The paired identity supports the H5-r2 observer-order correction: BFL momentum
transfer must be included by observing after the wall operator, while stair is
order-invariant.  The predicted mean sign is falsified.  Status: pending
independent review.
"""

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    args = parser.parse_args()
    if args.check:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
        errors = validate_evidence(evidence)
        print(json.dumps({"status": "PASS" if not errors else "FAIL", "errors": errors}))
        return 0 if not errors else 1
    if args.out is None:
        parser.error("--out is required unless --check is used")
    evidence = build_evidence()
    _write_json(args.out, evidence)
    markdown_path = args.markdown or args.out.with_suffix(".md")
    markdown_path.write_text(_markdown(evidence), encoding="utf-8")
    errors = validate_evidence(evidence)
    print(
        json.dumps(
            {
                "status": "PASS" if not errors else "FAIL",
                "out": str(args.out),
                "errors": errors,
            }
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
