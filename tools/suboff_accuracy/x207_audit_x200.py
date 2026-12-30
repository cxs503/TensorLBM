#!/usr/bin/env python3
"""X207: independent adversarial audit of the X200 BFL observer evidence.

The audit has two legs:

* replay the X200 local sparse BFL update and the production sparse BFL
  kernel on identical states from the same L=20 and L=30 micro-trajectories;
* replay predeclared single-concept mutations against the X200 evidence
  validator and a strict, canonical-bound validator.

No experimental C_T claim is made.  The parity states are diagnostic Re=1000
micro-runs and are not stationary.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorlbm.bfl_common import bfl_boundary_link_indices, bfl_bounce_back_sparse
from tensorlbm.control_volume_force import (
    box_control_volume,
    fluid_momentum,
    observe_control_volume_force,
)
from tensorlbm.d3q19 import equilibrium3d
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
from tools.suboff_accuracy import x200_bfl_observer_audit as x200

SCHEMA = "suboff-x207-x200-adversarial-audit/v1"
TARGET_COMMIT = "ea63d44a990bc9130ea22d8749856ea251ce30a8"
CANONICAL_EVIDENCE = _REPO_ROOT / "docs/suboff_accuracy/X200_bfl_observer_audit.json"
DEFAULT_OUT = _REPO_ROOT / "docs/suboff_accuracy/X207_x200_adversarial_audit.json"
DEFAULT_MARKDOWN = _REPO_ROOT / "docs/suboff_accuracy/X207_x200_adversarial_audit.md"
CANONICAL_SEMANTIC_SHA256 = "fc623bb47ab592626647d41d0fc647de2c6375f85858f526ba588729b71a80b5"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _source_hashes() -> dict[str, str]:
    paths = {
        "x207_audit_tool": Path(__file__),
        "x200_audit_tool": _REPO_ROOT / "tools/suboff_accuracy/x200_bfl_observer_audit.py",
        "bfl_common": _REPO_ROOT / "src/tensorlbm/bfl_common.py",
        "boundary_primitives": _REPO_ROOT / "src/tensorlbm/_boundary_primitives.py",
        "control_volume_force": _REPO_ROOT / "src/tensorlbm/control_volume_force.py",
        "interpolated_bc_suboff": _REPO_ROOT / "src/tensorlbm/interpolated_bc_suboff.py",
        "suboff_cad": _REPO_ROOT / "src/tensorlbm/suboff_cad.py",
        "d3q19": _REPO_ROOT / "src/tensorlbm/d3q19.py",
        "perf_solver": _REPO_ROOT / "src/tensorlbm/perf_solver.py",
        "force_convergence": _REPO_ROOT / "src/tensorlbm/force_convergence.py",
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True
    ).strip()


def _semantic_hash(evidence: dict) -> str:
    payload = copy.deepcopy(evidence)
    payload.pop("created_utc", None)
    for group in ("cases", "geometry_qualified_cases"):
        for case in payload.get(group, {}).values():
            case.pop("created_utc", None)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _close(actual: Any, expected: Any, *, rel_tol: float = 1.0e-12, abs_tol: float = 1.0e-15) -> bool:
    if expected is None:
        return actual is None
    try:
        expected_float = float(expected)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(expected_float):
        return actual is None
    if actual is None:
        return False
    try:
        actual_float = float(actual)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(actual_float):
        return False
    return math.isclose(actual_float, expected_float, rel_tol=rel_tol, abs_tol=abs_tol)


def _strict_invariant_errors(evidence: dict) -> list[str]:
    errors: list[str] = []
    if evidence.get("schema") != x200.SCHEMA:
        errors.append("schema")
    if evidence.get("source_sha256") is not None:
        errors.append("unexpected_top_level_source_sha256")
    for group, expected_L, require_cb in (
        ("cases", 20.0, False),
        ("geometry_qualified_cases", 30.0, True),
    ):
        cases = evidence.get(group, {})
        if set(cases) != {"bfl", "stair"}:
            errors.append(f"{group}:case_set")
            continue
        for wall, case in cases.items():
            prefix = f"{group}:{wall}"
            if case.get("source_sha256") != x200._source_hashes():
                errors.append(f"{prefix}:source_sha256")
            params = case.get("parameters", {})
            expected_params = {
                "L_lat": expected_L,
                "Re": 1000.0,
                "Ma": 0.1,
                "steps": 40,
                "warmup_steps": 10,
                "sample_interval": 1,
                "sample_count": 30,
            }
            for key, value in expected_params.items():
                if params.get(key) != value:
                    errors.append(f"{prefix}:parameter:{key}")
            samples = case.get("samples", [])
            expected_steps = list(range(11, 41))
            if [row.get("step") for row in samples] != expected_steps:
                errors.append(f"{prefix}:sample_steps")
            force = case.get("force", {})
            denominator = force.get("normalization_denominator")
            if not isinstance(denominator, (int, float)) or not math.isfinite(denominator) or denominator <= 0:
                errors.append(f"{prefix}:normalization_denominator")
                denominator = None
            residuals: list[float] = []
            relative_residuals: list[float] = []
            order_differences: list[float] = []
            for index, row in enumerate(samples):
                try:
                    pre_fx = float(row["prewall_Fx"])
                    post_fx = float(row["postwall_Fx"])
                    delta_p = float(row["independent_delta_P_BFL_x"])
                    production_delta = float(row["production_fluid_momentum_delta_x"])
                except (KeyError, TypeError, ValueError):
                    errors.append(f"{prefix}:sample:{index}:numeric_fields")
                    continue
                residual = post_fx - pre_fx + delta_p
                residuals.append(abs(residual))
                if abs(delta_p) > 0:
                    relative_residuals.append(abs(residual) / abs(delta_p))
                order_differences.append(abs(post_fx - pre_fx))
                if abs(production_delta - delta_p) > 1.0e-10:
                    errors.append(f"{prefix}:sample:{index}:link_production")
                if denominator is not None:
                    if not _close(row.get("prewall_C_T"), pre_fx / denominator):
                        errors.append(f"{prefix}:sample:{index}:prewall_C_T")
                    if not _close(row.get("postwall_C_T"), post_fx / denominator):
                        errors.append(f"{prefix}:sample:{index}:postwall_C_T")
            identity = case.get("identity", {})
            if residuals and not _close(identity.get("max_abs_residual_x"), max(residuals), abs_tol=1.0e-12):
                errors.append(f"{prefix}:identity:max_abs_residual_x")
            if relative_residuals and not _close(
                identity.get("max_relative_residual"), max(relative_residuals), abs_tol=1.0e-12
            ):
                errors.append(f"{prefix}:identity:max_relative_residual")
            if order_differences and not _close(
                identity.get("max_abs_post_minus_pre_Fx"), max(order_differences), abs_tol=1.0e-12
            ):
                errors.append(f"{prefix}:identity:max_abs_post_minus_pre_Fx")
            if samples:
                mean_order = float(np.mean([row["post_minus_pre_Fx"] for row in samples]))
                mean_delta = float(np.mean([row["independent_delta_P_BFL_x"] for row in samples]))
                if not _close(identity.get("mean_post_minus_pre_Fx"), mean_order, abs_tol=1.0e-12):
                    errors.append(f"{prefix}:identity:mean_post_minus_pre_Fx")
                if not _close(identity.get("mean_independent_delta_P_BFL_x"), mean_delta, abs_tol=1.0e-12):
                    errors.append(f"{prefix}:identity:mean_independent_delta_P_BFL_x")
                positive = sum(row["post_minus_pre_Fx"] > 1.0e-12 for row in samples)
                negative = sum(row["post_minus_pre_Fx"] < -1.0e-12 for row in samples)
                zero = len(samples) - positive - negative
                if identity.get("positive_difference_steps") != positive:
                    errors.append(f"{prefix}:identity:positive_difference_steps")
                if identity.get("negative_difference_steps") != negative:
                    errors.append(f"{prefix}:identity:negative_difference_steps")
                if identity.get("zero_difference_steps") != zero:
                    errors.append(f"{prefix}:identity:zero_difference_steps")
            stationarity = case.get("stationarity", {})
            try:
                block_size = int(params["stationarity_block_samples"])
                assessed = assess_force_stationarity(
                    [row["postwall_C_T"] for row in samples],
                    block_size=block_size,
                    minimum_blocks=8,
                )
                expected_stationary = bool(
                    assessed.finite
                    and assessed.sufficiently_sampled
                    and assessed.half_mean_drift_pct <= 2.0
                    and assessed.linear_trend_pct <= 1.0
                    and assessed.confidence95_half_width_pct <= 1.0
                )
                if stationarity.get("stationary") is not expected_stationary:
                    errors.append(f"{prefix}:stationarity:stationary")
                if stationarity.get("label") != ("定常" if expected_stationary else "未定常"):
                    errors.append(f"{prefix}:stationarity:label")
                assessed_dict = assessed.to_dict()
                for key in ("block_count", "sample_count", "block_size", "finite", "sufficiently_sampled"):
                    if stationarity.get(key) != assessed_dict.get(key):
                        errors.append(f"{prefix}:stationarity:{key}")
                for key in (
                    "half_mean_drift_pct",
                    "linear_trend_pct",
                    "confidence95_half_width_pct",
                    "mean",
                ):
                    if not _close(stationarity.get(key), assessed_dict.get(key), abs_tol=1.0e-12):
                        errors.append(f"{prefix}:stationarity:{key}")
            except (KeyError, TypeError, ValueError):
                errors.append(f"{prefix}:stationarity:recompute")
            geometry = case.get("geometry", {})
            if geometry.get("geometry_qualified") is not require_cb:
                errors.append(f"{prefix}:geometry_qualified")
            if require_cb and geometry.get("validation", {}).get("voxel_cb_within_3pct") is not True:
                errors.append(f"{prefix}:geometry:voxel_cb_within_3pct")
            if force.get("C_T_ref") is not None or force.get("eligible_for_error_budget") is not False:
                errors.append(f"{prefix}:force_claim")
    adjudication = evidence.get("prereg_adjudication", {})
    if adjudication.get("identity_hypothesis") != "confirmed":
        errors.append("prereg:identity")
    if adjudication.get("predicted_sign") != "falsified":
        errors.append("prereg:sign")
    return errors


def strict_validate_evidence(evidence: dict) -> list[str]:
    errors = _strict_invariant_errors(evidence)
    try:
        digest = _semantic_hash(evidence)
    except (TypeError, ValueError) as exc:
        errors.append(f"canonical_semantic_sha256:{type(exc).__name__}")
    else:
        if digest != CANONICAL_SEMANTIC_SHA256:
            errors.append("canonical_semantic_sha256")
    return errors


def _local_link_map(links: Iterable[dict]) -> dict[tuple[int, int, int], str]:
    result: dict[tuple[int, int, int], str] = {}
    for link in links:
        direction = int(link["direction"])
        for idx, upstream, q in zip(
            link["flat_idx"].tolist(), link["upstream_flat_idx"].tolist(), link["q"].tolist()
        ):
            result[(direction, int(idx), int(upstream))] = float(q).hex()
    return result


def _production_link_map(links: Any) -> dict[tuple[int, int, int], str]:
    result: dict[tuple[int, int, int], str] = {}
    for direction, idx, upstream, q in zip(
        links.link_dir.tolist(),
        links.link_idx.tolist(),
        links.link_up_idx.tolist(),
        links.link_q.tolist(),
    ):
        result[(int(direction), int(idx), int(upstream))] = float(q).hex()
    return result


def _compare_links(local_links: list[dict], production_links: Any) -> dict:
    local = _local_link_map(local_links)
    production = _production_link_map(production_links)
    local_keys = set(local)
    production_keys = set(production)
    common = local_keys & production_keys
    missing = sorted(production_keys - local_keys)
    extra = sorted(local_keys - production_keys)
    q_mismatch = sorted(key for key in common if local[key] != production[key])
    return {
        "local_link_count": len(local),
        "production_link_count": len(production),
        "symmetric_difference": len(missing) + len(extra),
        "missing_in_local": len(missing),
        "extra_in_local": len(extra),
        "q_mismatch_count": len(q_mismatch),
        "link_set_identical": not missing and not extra and not q_mismatch,
        "missing_examples": missing[:5],
        "extra_examples": extra[:5],
        "q_mismatch_examples": q_mismatch[:5],
    }


def run_parity_case(
    L: float,
    *,
    Re: float = 1000.0,
    Ma: float = 0.1,
    steps: int = 40,
    warmup: int = 10,
    threads: int = 2,
) -> dict:
    """Replay a micro-trajectory and compare local and production BFL outputs."""
    started = time.monotonic()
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
    control_volume = box_control_volume(
        (nz, ny, nx), x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1, device="cpu"
    )

    mask, q_field = compute_q_suboff(
        nx,
        ny,
        nz,
        cx,
        cy,
        cz,
        L,
        device=solid.device,
        solid_mask=solid,
    )
    local_links, local_diagnostics = x200._sparse_bfl_links(
        nx, ny, nz, cx, cy, cz, L, solid
    )
    production_links = bfl_boundary_link_indices(mask, q_field, lattice="D3Q19")
    link_comparison = _compare_links(local_links, production_links)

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

    collision_buffer = LBMStepBuffer.for_lattice("D3Q19", nz, ny, nx, device="cpu")
    flow_through_steps = nx / u_in
    force_denominator = 0.5 * u_in * u_in * analytic_area
    max_abs_population = 0.0
    max_relative_population = 0.0
    max_abs_force = 0.0
    max_abs_ct = 0.0
    max_abs_momentum_delta = 0.0
    differing_entries = 0
    compared_entries = 0
    bitwise_identical = True
    sample_count = 0

    for step in range(1, steps + 1):
        is_sample = step > warmup
        f_old = f.clone() if is_sample else None
        f.view(19, -1)[:, solid_flat] = feq_rest[:, None]
        collide_bgk3d_inplace(f, tau, collision_buffer)
        f_post_collision = f
        f_prewall = torch.empty_like(f)
        x200._stream_into(f_post_collision, f_prewall)
        x200._far_field_inplace(f_prewall, feq_far)
        local_out = f_prewall.clone()
        x200._apply_sparse_bfl_inplace(local_out, f_post_collision, local_links)
        if is_sample:
            assert f_old is not None
            production_out = bfl_bounce_back_sparse(
                f_prewall, f_post_collision, production_links
            )
            difference = local_out - production_out
            abs_difference = difference.abs()
            max_abs_population = max(max_abs_population, float(abs_difference.max().item()))
            relative = abs_difference / production_out.abs().clamp_min(1.0e-6)
            max_relative_population = max(
                max_relative_population, float(relative.max().item())
            )
            differing_entries += int(torch.count_nonzero(difference).item())
            compared_entries += difference.numel()
            bitwise_identical = bitwise_identical and torch.equal(local_out, production_out)

            local_post = observe_control_volume_force(
                f_old, local_out, f_post_collision, control_volume, solid=solid
            )
            production_post = observe_control_volume_force(
                f_old, production_out, f_post_collision, control_volume, solid=solid
            )
            force_difference = (production_post.force_on_body - local_post.force_on_body).abs()
            max_abs_force = max(max_abs_force, float(force_difference.max().item()))
            max_abs_ct = max(max_abs_ct, float(force_difference[0].item()) / force_denominator)
            local_momentum_delta = fluid_momentum(
                local_out, control_volume, solid=solid
            ) - fluid_momentum(f_prewall, control_volume, solid=solid)
            production_momentum_delta = fluid_momentum(
                production_out, control_volume, solid=solid
            ) - fluid_momentum(f_prewall, control_volume, solid=solid)
            max_abs_momentum_delta = max(
                max_abs_momentum_delta,
                float((production_momentum_delta - local_momentum_delta).abs().max().item()),
            )
            sample_count += 1
        f = local_out

    return {
        "L": L,
        "parameters": {
            "Re": Re,
            "Ma": Ma,
            "steps": steps,
            "warmup_steps": warmup,
            "sample_count": sample_count,
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "flow_through_steps": flow_through_steps,
            "warmup_flowthroughs": warmup / flow_through_steps,
            "sample_window_fraction": sample_count / steps,
            "complete_flow_through_blocks": sample_count // max(1, int(math.ceil(flow_through_steps))),
            "dtype": "float32",
            "lattice": "D3Q19",
            "collision": "BGK",
        },
        "geometry": {
            "analytic_wetted_area_lu2": analytic_area,
            "analytic_prismatic_coefficient": analytic_cb,
            "voxel_prismatic_coefficient": voxel_cb,
            "voxel_cb_relative_difference_pct": cb_difference_pct,
            "geometry_qualified": cb_difference_pct <= 3.0,
            "local_bfl_diagnostics": local_diagnostics,
        },
        "link_comparison": link_comparison,
        "parity": {
            "compared_population_entries": compared_entries,
            "differing_population_entries": differing_entries,
            "bitwise_identical_all_samples": bitwise_identical,
            "max_abs_population_difference": max_abs_population,
            "max_relative_population_difference_abs_floor_1e-6": max_relative_population,
            "max_abs_force_difference": max_abs_force,
            "max_abs_C_T_difference": max_abs_ct,
            "max_abs_momentum_delta_difference": max_abs_momentum_delta,
        },
        "stationarity": {
            "stationary": False,
            "label": "未定常",
            "reason": "micro-run has fewer than eight complete flow-through blocks",
        },
        "physical_C_T_claim": False,
        "reference_note": "No experimental reference is used at Re=1000; parity is diagnostic only.",
        "source_sha256": _source_hashes(),
        "source_commit": _git_commit(),
        "wall_s": time.monotonic() - started,
    }


def _mutate_evidence(evidence: dict, mutation_id: str) -> dict:
    mutated = copy.deepcopy(evidence)
    if mutation_id == "source_commit":
        mutated["cases"]["bfl"]["source_commit"] = "0" * 40
    elif mutation_id == "sample_step":
        mutated["cases"]["bfl"]["samples"][0]["step"] = 999
    elif mutation_id == "prewall_C_T":
        mutated["cases"]["bfl"]["samples"][0]["prewall_C_T"] += 1.0
    elif mutation_id == "postwall_C_T":
        mutated["cases"]["bfl"]["samples"][0]["postwall_C_T"] += 1.0
    elif mutation_id == "normalization_denominator":
        mutated["cases"]["bfl"]["force"]["normalization_denominator"] *= 2.0
    elif mutation_id == "normalization_text":
        mutated["cases"]["bfl"]["force"]["normalization"] = "forged normalization"
    elif mutation_id == "mean_force_difference":
        mutated["cases"]["bfl"]["identity"]["mean_post_minus_pre_Fx"] += 1.0
    elif mutation_id == "mean_momentum_difference":
        mutated["cases"]["bfl"]["identity"]["mean_independent_delta_P_BFL_x"] += 1.0
    elif mutation_id == "positive_count":
        mutated["cases"]["bfl"]["identity"]["positive_difference_steps"] += 1
    elif mutation_id == "negative_count":
        mutated["cases"]["bfl"]["identity"]["negative_difference_steps"] += 1
    elif mutation_id == "zero_count":
        mutated["cases"]["bfl"]["identity"]["zero_difference_steps"] += 1
    elif mutation_id == "stationarity_mean":
        mutated["cases"]["bfl"]["stationarity"]["mean"] = 0.0
    elif mutation_id == "stationarity_half_drift":
        mutated["cases"]["bfl"]["stationarity"]["half_mean_drift_pct"] = 0.0
    elif mutation_id == "stationarity_trend":
        mutated["cases"]["bfl"]["stationarity"]["linear_trend_pct"] = 0.0
    elif mutation_id == "analytic_area":
        mutated["cases"]["bfl"]["geometry"]["analytic_wetted_area_lu2"] *= 2.0
    elif mutation_id == "environment_version":
        mutated["cases"]["bfl"]["environment"]["torch_version"] = "forged"
    else:
        raise KeyError(mutation_id)
    return mutated


MUTATIONS = (
    ("source_commit", "change the recorded source commit"),
    ("sample_step", "change one raw sample step index"),
    ("prewall_C_T", "change one raw pre-wall C_T"),
    ("postwall_C_T", "change one raw post-wall C_T"),
    ("normalization_denominator", "change the force normalization denominator"),
    ("normalization_text", "change the normalization declaration"),
    ("mean_force_difference", "change the mean post-minus-pre force summary"),
    ("mean_momentum_difference", "change the mean BFL momentum summary"),
    ("positive_count", "change the positive-difference count"),
    ("negative_count", "change the negative-difference count"),
    ("zero_count", "change the zero-difference count"),
    ("stationarity_mean", "forge the stationarity mean"),
    ("stationarity_half_drift", "forge the half-window drift"),
    ("stationarity_trend", "forge the linear trend"),
    ("analytic_area", "change the analytic wetted area"),
    ("environment_version", "change the recorded runtime version"),
)


def _reverse_dict_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_dict_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_dict_order(item) for item in value]
    return value


def _legal_control(evidence: dict, control_id: str) -> dict:
    controlled = copy.deepcopy(evidence)
    if control_id == "top_level_key_order":
        controlled = {key: controlled[key] for key in reversed(list(controlled))}
    elif control_id == "nested_case_key_order":
        controlled["cases"]["bfl"] = {
            key: controlled["cases"]["bfl"][key]
            for key in reversed(list(controlled["cases"]["bfl"]))
        }
    elif control_id == "sample_row_key_order":
        controlled["cases"]["bfl"]["samples"][0] = {
            key: controlled["cases"]["bfl"]["samples"][0][key]
            for key in reversed(list(controlled["cases"]["bfl"]["samples"][0]))
        }
    elif control_id == "top_level_created_utc":
        controlled["created_utc"] = "2000-01-01T00:00:00+00:00"
    elif control_id == "case_created_utc":
        controlled["cases"]["bfl"]["created_utc"] = "2000-01-01T00:00:00+00:00"
    elif control_id == "json_whitespace_roundtrip":
        controlled = json.loads(json.dumps(controlled, indent=7, sort_keys=False))
    else:
        raise KeyError(control_id)
    return controlled


LEGAL_CONTROLS = (
    ("top_level_key_order", "reorder top-level keys"),
    ("nested_case_key_order", "reorder one case dictionary"),
    ("sample_row_key_order", "reorder one sample row"),
    ("top_level_created_utc", "change only the volatile top-level timestamp"),
    ("case_created_utc", "change only a volatile case timestamp"),
    ("json_whitespace_roundtrip", "change JSON whitespace and indentation"),
)


def replay_mutations(evidence: dict) -> dict:
    rows = []
    for mutation_id, description in MUTATIONS:
        mutated = _mutate_evidence(evidence, mutation_id)
        old_errors = x200.validate_evidence(mutated)
        strict_errors = strict_validate_evidence(mutated)
        rows.append(
            {
                "id": mutation_id,
                "description": description,
                "old_accepted": not old_errors,
                "old_errors": old_errors,
                "strict_accepted": not strict_errors,
                "strict_errors": strict_errors,
            }
        )
    controls = []
    for control_id, description in LEGAL_CONTROLS:
        controlled = _legal_control(evidence, control_id)
        old_errors = x200.validate_evidence(controlled)
        strict_errors = strict_validate_evidence(controlled)
        controls.append(
            {
                "id": control_id,
                "description": description,
                "old_accepted": not old_errors,
                "old_errors": old_errors,
                "strict_accepted": not strict_errors,
                "strict_errors": strict_errors,
            }
        )
    return {
        "canonical_semantic_sha256": _semantic_hash(evidence),
        "old_canonical_errors": x200.validate_evidence(evidence),
        "strict_canonical_errors": strict_validate_evidence(evidence),
        "mutations": rows,
        "legal_controls": controls,
        "summary": {
            "n_mutations": len(rows),
            "old_false_accepts": sum(row["old_accepted"] for row in rows),
            "strict_rejections": sum(not row["strict_accepted"] for row in rows),
            "n_legal_controls": len(controls),
            "old_legal_accepts": sum(row["old_accepted"] for row in controls),
            "strict_legal_accepts": sum(row["strict_accepted"] for row in controls),
        },
    }


def run_audit() -> dict:
    canonical = json.loads(CANONICAL_EVIDENCE.read_text(encoding="utf-8"))
    parity = {
        "L20": run_parity_case(20.0),
        "L30": run_parity_case(30.0),
    }
    mutation_replay = replay_mutations(canonical)
    parity_summary = {
        "link_sets_identical": all(
            case["link_comparison"]["link_set_identical"] for case in parity.values()
        ),
        "bitwise_identical": all(
            case["parity"]["bitwise_identical_all_samples"] for case in parity.values()
        ),
        "max_abs_population_difference": max(
            case["parity"]["max_abs_population_difference"] for case in parity.values()
        ),
        "max_relative_population_difference_abs_floor_1e-6": max(
            case["parity"]["max_relative_population_difference_abs_floor_1e-6"]
            for case in parity.values()
        ),
        "max_abs_force_difference": max(
            case["parity"]["max_abs_force_difference"] for case in parity.values()
        ),
    }
    parity_summary["within_preregistered_tolerance"] = bool(
        parity_summary["max_abs_population_difference"] <= 1.0e-5
        and parity_summary["max_relative_population_difference_abs_floor_1e-6"] <= 1.0e-5
    )
    return {
        "schema": SCHEMA,
        "created_utc": _utc_now(),
        "target_commit": TARGET_COMMIT,
        "audit_commit": _git_commit(),
        "scope": "local micro-state parity and static evidence mutation replay; no experimental accuracy claim",
        "independence_limitations": [
            "same executor and same geometry helpers as X200",
            "production parity uses the public sparse BFL kernel but the same X200 micro-trajectory",
            "no different-model review has been performed",
        ],
        "canonical_evidence": {
            "path": "docs/suboff_accuracy/X200_bfl_observer_audit.json",
            "semantic_sha256": _semantic_hash(canonical),
            "recorded_source_commit": canonical["cases"]["bfl"]["source_commit"],
        },
        "parity": parity,
        "parity_summary": parity_summary,
        "mutation_replay": mutation_replay,
        "resources": {
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "parity_wall_s": sum(case["wall_s"] for case in parity.values()),
        },
        "checks_not_run": [
            "long-run stationarity",
            "remote or GPU execution",
            "grid convergence",
            "experimental C_T accuracy",
            "different-model independent review",
        ],
    }


def validate_audit(payload: dict) -> list[str]:
    errors: list[str] = []
    if payload.get("schema") != SCHEMA:
        errors.append("schema")
    if payload.get("target_commit") != TARGET_COMMIT:
        errors.append("target_commit")
    if payload.get("canonical_evidence", {}).get("semantic_sha256") != CANONICAL_SEMANTIC_SHA256:
        errors.append("canonical_semantic_sha256")
    parity = payload.get("parity", {})
    if set(parity) != {"L20", "L30"}:
        errors.append("parity_case_set")
    current_hashes = _source_hashes()
    for key, expected_L in (("L20", 20.0), ("L30", 30.0)):
        case = parity.get(key, {})
        if case.get("L") != expected_L:
            errors.append(f"{key}:L")
        if case.get("source_sha256") != current_hashes:
            errors.append(f"{key}:source_sha256")
        if case.get("physical_C_T_claim") is not False:
            errors.append(f"{key}:physical_C_T_claim")
        if case.get("stationarity", {}).get("stationary") is not False:
            errors.append(f"{key}:stationarity")
        link_comparison = case.get("link_comparison", {})
        if link_comparison.get("symmetric_difference") != 0:
            errors.append(f"{key}:link_symmetric_difference")
        if link_comparison.get("q_mismatch_count") != 0:
            errors.append(f"{key}:link_q_mismatch")
        if link_comparison.get("link_set_identical") is not True:
            errors.append(f"{key}:link_set_identical")
        metrics = case.get("parity", {})
        if metrics.get("max_abs_population_difference", math.inf) > 1.0e-5:
            errors.append(f"{key}:max_abs_population_difference")
        if metrics.get("max_relative_population_difference_abs_floor_1e-6", math.inf) > 1.0e-5:
            errors.append(f"{key}:max_relative_population_difference")
    parity_summary = payload.get("parity_summary", {})
    if parity_summary.get("link_sets_identical") is not True:
        errors.append("parity_summary:link_sets_identical")
    if parity_summary.get("within_preregistered_tolerance") is not True:
        errors.append("parity_summary:within_preregistered_tolerance")
    if parity_summary.get("max_abs_population_difference", math.inf) > 1.0e-5:
        errors.append("parity_summary:max_abs_population_difference")
    if parity_summary.get("max_relative_population_difference_abs_floor_1e-6", math.inf) > 1.0e-5:
        errors.append("parity_summary:max_relative_population_difference")
    replay = payload.get("mutation_replay", {})
    summary = replay.get("summary", {})
    expected_summary = {
        "n_mutations": 16,
        "strict_rejections": 16,
        "n_legal_controls": 6,
        "old_legal_accepts": 6,
        "strict_legal_accepts": 6,
    }
    for key, value in expected_summary.items():
        if summary.get(key) != value:
            errors.append(f"mutation_summary:{key}")
    if summary.get("old_false_accepts", 0) < 12:
        errors.append("mutation_summary:old_false_accepts_lt_12")
    if replay.get("old_canonical_errors") != [] or replay.get("strict_canonical_errors") != []:
        errors.append("canonical_gate_errors")
    if len(replay.get("mutations", [])) != 16 or len(replay.get("legal_controls", [])) != 6:
        errors.append("mutation_row_count")
    resources = payload.get("resources", {})
    if resources.get("remote_jobs") != 0 or resources.get("gpu_jobs") != 0 or resources.get("node_hours") != 0.0:
        errors.append("resources")
    return errors


def _markdown(payload: dict) -> str:
    parity = payload["parity"]
    parity_summary = payload["parity_summary"]
    replay = payload["mutation_replay"]
    summary = replay["summary"]
    parity_rows = []
    for key in ("L20", "L30"):
        case = parity[key]
        link = case["link_comparison"]
        metric = case["parity"]
        parity_rows.append(
            f"| {key} | {link['local_link_count']} | {link['production_link_count']} | "
            f"{link['symmetric_difference']} | {metric['differing_population_entries']} | "
            f"{metric['max_abs_population_difference']:.12g} | "
            f"{metric['max_relative_population_difference_abs_floor_1e-6']:.12g} | "
            f"{metric['max_abs_force_difference']:.12g} | {metric['bitwise_identical_all_samples']} |"
        )
    mutation_rows = [
        f"| {row['id']} | {row['old_accepted']} | {row['strict_accepted']} |"
        for row in replay["mutations"]
    ]
    any_difference = any(
        case["parity"]["differing_population_entries"] > 0 for case in parity.values()
    )
    parity_finding = (
        "The local X200 update is not bit-identical to the production sparse kernel; "
        "the measured differences are listed above."
        if any_difference
        else "The local X200 update was bit-identical to the production sparse kernel in both micro-trajectories."
    )
    return f"""# X207 adversarial audit of the X200 BFL observer evidence

## Scope and independence

Reviewed target commit: `{TARGET_COMMIT}`.  The audit reconstructs the X200
micro-trajectory, compares its local sparse BFL update with the production
`bfl_bounce_back_sparse` kernel on identical states, and replays
{summary['n_mutations']} predeclared single-concept evidence mutations.

Independence limitations: same executor and geometry helpers as X200; the
production comparison uses the same X200 trajectory; no different-model review
has been performed.  The L=20 and L=30 states are Re=1000 diagnostics, are
**未定常**, and carry no experimental reference or engineering-acceptance claim.

## Production-kernel parity

| case | local links | production links | link symmetric difference | differing population entries | max abs population difference | max relative difference (floor 1e-6) | max abs force difference | bitwise identical |
|---|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(parity_rows)}

{parity_finding}  The link-set comparison includes direction, destination,
upstream index, and the exact float32 q value.

## Evidence-gate mutation replay

The frozen X200 canonical artifact has semantic SHA-256
`{CANONICAL_SEMANTIC_SHA256}`.  The old X200 validator falsely accepted
**{summary['old_false_accepts']}/{summary['n_mutations']}** predeclared mutations.
The X207 strict validator rejected
**{summary['strict_rejections']}/{summary['n_mutations']}** and accepted the
canonical artifact plus **{summary['strict_legal_accepts']}/{summary['n_legal_controls']}**
legal controls.  The old validator accepted
**{summary['old_legal_accepts']}/{summary['n_legal_controls']}** legal controls.

| mutation | X200 accepted | X207 strict accepted |
|---|---|---|
{chr(10).join(mutation_rows)}

## Severity-ranked findings

1. **HIGH — evidence gate fail-open (runtime-confirmed).**  X200 does not bind
   the recorded source commit, sample step sequence, raw C_T values,
   normalization denominator/text, identity means/counts, stationarity metrics,
   analytic area, or runtime version.  The mutation replay shows
   {summary['old_false_accepts']}/{summary['n_mutations']} false accepts.
2. **MEDIUM — production parity is not established by the X200 identity alone (source-confirmed).**
   X200 computes both the post-wall force and its “independent” BFL momentum
   term from the same local `_apply_sparse_bfl_inplace` output.  The identity is
   therefore an algebraic control-volume invariant for that local operator; it
   does not by itself prove equivalence to the production sparse BFL kernel.
   X207 supplies the missing comparison: link sets and q values match exactly,
   bitwise identity is {parity_summary['bitwise_identical']}, and the largest
   population/force differences are
   {parity_summary['max_abs_population_difference']:.12g} and
   {parity_summary['max_abs_force_difference']:.12g}.  The measured parity is
   within the predeclared 1e-5 tolerance, but it is not bitwise.
3. **MEDIUM — stationarity and geometry summaries are not authenticated (runtime-confirmed).**
   The old validator checks selected flags but accepts forged stationarity
   mean/drift/trend and analytic wetted area.  These fields must not be used as
   evidence eligibility without the strict binding.
4. **LOW — claim wording is easy to overread.**  The phrase “production fluid
   momentum delta” in X200 refers to `fluid_momentum` applied to the local
   kernel output, not to a separate production-kernel execution.  The phrase
   should be narrowed or paired with the X207 parity leg.

## Reproduction and checks not run

Run `PYTHONPATH=src:$PWD python3 tools/suboff_accuracy/x207_audit_x200.py --check`
to validate the stored audit, or use `--out`/`--markdown` to regenerate it.
Tests are in `tools/suboff_accuracy/x207_test_audit_x200.py`.

Not run: long-run stationarity, remote or GPU execution, grid convergence,
experimental C_T accuracy, and different-model independent review.

## Disposition

**Request changes** to the X200 evidence gate and claim wording before its
result is used as production-kernel parity evidence.  The algebraic observer
identity remains useful, but only within the local operator actually executed.
The strict companion gate is suitable for binding the frozen artifact; final
engineering acceptance remains pending independent review.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--evidence", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.check:
        payload = json.loads(args.evidence.read_text(encoding="utf-8"))
        errors = validate_audit(payload)
        print(json.dumps({"status": "OK" if not errors else "FAIL", "errors": errors}, ensure_ascii=False))
        return 0 if not errors else 1
    if args.out is None:
        parser.error("--out is required unless --check is used")
    payload = run_audit()
    _write_json(args.out, payload)
    markdown_path = args.markdown or args.out.with_suffix(".md")
    markdown_path.write_text(_markdown(payload), encoding="utf-8")
    errors = validate_audit(payload)
    print(
        json.dumps(
            {
                "status": "OK" if not errors else "FAIL",
                "out": str(args.out),
                "errors": errors,
                "old_false_accepts": payload["mutation_replay"]["summary"]["old_false_accepts"],
                "strict_rejections": payload["mutation_replay"]["summary"]["strict_rejections"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
