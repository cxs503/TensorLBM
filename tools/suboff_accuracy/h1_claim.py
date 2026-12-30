#!/usr/bin/env python3
"""Cell-budget, execution, and frozen-gate analysis for the SUBOFF H1 claim.

The module deliberately uses the repository's production geometry planner and
nested-AMR frontend.  It does not implement a second solver or alter any
existing test.  ``plan`` reports exact planner allocations; ``run`` invokes
the existing frontend and writes a compact evidence summary; ``analyze``
recomputes the frozen stationarity and resistance gates from raw step records.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch

from tensorlbm.suboff_cad import SuboffConfig, build_suboff_mask, suboff_radius_profile
from tensorlbm.suboff_static_amr import (
    build_fine_suboff_mask,
    build_nested_fine_suboff_mask,
    plan_nested_suboff_static_amr,
    plan_suboff_static_amr,
)

MODEL_LENGTH_M = 4.356
REFERENCE_CT = 0.003142
REFERENCE_RE = 1.1647e7
DELTA_OVER_L = 0.023
STUDENT_T_95_DF7 = 2.364624


@dataclass(frozen=True)
class ExtentMask:
    """Minimal boolean-mask interface needed by the production planner.

    Deep plans can be enormous.  The planner only queries ``ndim``, ``dtype``,
    ``shape`` and the two nonzero extrema.  Exact CAD regeneration maps those
    extrema through each 2:1 box, so this representation avoids allocating a
    multi-gigabyte mask while preserving the planner's integer arithmetic.
    """

    shape: tuple[int, int, int]
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    @property
    def ndim(self) -> int:
        return 3

    @property
    def dtype(self) -> torch.dtype:
        return torch.bool

    def nonzero(self, as_tuple: bool = False) -> torch.Tensor:
        if as_tuple:
            raise TypeError("the planner requests indices, not tuple indices")
        return torch.tensor([self.lower, self.upper], dtype=torch.long)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extents(mask: torch.Tensor) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    indices = mask.nonzero(as_tuple=False)
    lower = tuple(int(indices[:, axis].min().item()) for axis in range(3))
    upper = tuple(int(indices[:, axis].max().item()) for axis in range(3))
    return lower, upper



def _exact_cad_extents(
    shape: tuple[int, int, int],
    center: tuple[float, float, float],
    length: float,
    config: SuboffConfig,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return exact nonzero extents without materialising the 3-D mask.

    The bare hull is a union of axial disks.  Its x extents follow from the
    axial columns that contain at least one radial grid point; its y/z extents
    follow from the largest admitted disk.  This is the same float32 arithmetic
    as ``suboff_hull_mask`` but costs O(nx + ny*nz) instead of O(nx*ny*nz).
    """
    nz, ny, nx = shape
    cx, cy, cz = center
    xx = torch.arange(nx, dtype=torch.float32)
    xi = (xx - (cx - length / 2.0)) / length
    radius_profile = suboff_radius_profile(xi.numpy(), config)
    radii = torch.tensor(radius_profile * (config.r_over_l * length), dtype=torch.float32)
    yy = torch.arange(ny, dtype=torch.float32).view(1, ny)
    zz = torch.arange(nz, dtype=torch.float32).view(nz, 1)
    radial_distance = torch.sqrt((yy - cy) ** 2 + (zz - cz) ** 2)
    in_axial = (xi >= 0.0) & (xi <= 1.0)
    admitted_x = in_axial & (radii >= radial_distance.min())
    x_indices = admitted_x.nonzero(as_tuple=False).flatten()
    if x_indices.numel() == 0:
        raise ValueError("the planned block contains no bare-hull cells")
    admitted_radial = radial_distance <= radii[admitted_x].max()
    zy_indices = admitted_radial.nonzero(as_tuple=False)
    lower = (
        int(zy_indices[:, 0].min().item()),
        int(zy_indices[:, 1].min().item()),
        int(x_indices.min().item()),
    )
    upper = (
        int(zy_indices[:, 0].max().item()),
        int(zy_indices[:, 1].max().item()),
        int(x_indices.max().item()),
    )
    return lower, upper


def _plan_extents(plan: Any, center: tuple[float, float, float], config: SuboffConfig) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    origin_x, origin_y, origin_z = plan.fine_origin_coarse_xyz
    ratio = plan.cumulative_ratio
    local_center = ((center[0] - origin_x) * ratio, (center[1] - origin_y) * ratio, (center[2] - origin_z) * ratio)
    return _exact_cad_extents(
        tuple(int(value) for value in plan.fine_physical_shape),
        local_center,
        float(plan.effective_hull_length_cells),
        config,
    )

def _mapped_child_extents(
    plan: Any,
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    box = plan.box_in_outer_allocated_coordinates
    origin_zyx = (box.z0, box.y0, box.x0)
    child_lower = tuple((value + 1 - int(origin)) * 2 for value, origin in zip(lower, origin_zyx))
    child_upper = tuple((value + 1 - int(origin)) * 2 for value, origin in zip(upper, origin_zyx))
    return child_lower, child_upper


def _plan_series(
    *,
    hull_length: int,
    max_depth: int,
    margins: Sequence[tuple[int, int]],
    verify_masks: bool,
) -> dict[str, Any]:
    nx = 5 * hull_length
    ny = hull_length
    nz = hull_length
    center = (0.30 * nx, ny / 2.0, nz / 2.0)
    config = SuboffConfig()
    coarse_solid, _ = build_suboff_mask(
        "bare_hull",
        nx,
        ny,
        nz,
        cx=center[0],
        cy=center[1],
        cz=center[2],
        length=float(hull_length),
        config=config,
        device="cpu",
    )
    outer_margin, outer_wake = margins[0]
    plan = plan_suboff_static_amr(
        coarse_solid,
        coarse_hull_length=float(hull_length),
        ratio=2,
        wall_margin=outer_margin,
        wake_cells=outer_wake,
        ghost=1,
    )
    fine_solid, fine_geometry = build_fine_suboff_mask(
        plan,
        hull_type="bare_hull",
        coarse_center=center,
        config=config,
        device="cpu",
    )
    lower, upper = _extents(fine_solid)
    base_area_lu2 = float(fine_geometry["wetted_area_lu2"]) / 4.0
    area_m2 = base_area_lu2 * (MODEL_LENGTH_M / hull_length) ** 2
    records: list[dict[str, Any]] = []
    verification: list[dict[str, Any]] = []

    def append_record(depth: int, current_plan: Any, geometry: dict[str, Any]) -> None:
        ratio = 2**depth
        finest_length = float(current_plan.effective_hull_length_cells)
        area_lu2 = base_area_lu2 * ratio**2
        buffer = (
            int(current_plan.wall_buffer_finest_cells)
            if depth > 1
            else int(margins[0][0] * 2)
        )
        level_cells = (
            int(current_plan.additional_allocated_cells)
            if depth > 1
            else int(current_plan.fine_allocated_cells)
        )
        delta_cells = DELTA_OVER_L * finest_length
        records.append(
            {
                "refinement_depth": depth,
                "hierarchy_levels_including_root": depth + 1,
                "cumulative_refinement_ratio": ratio,
                "finest_hull_length_cells": finest_length,
                "level_allocated_cells": level_cells,
                "cumulative_allocated_cells": int(current_plan.total_allocated_cells),
                "fine_physical_shape_zyx": list(current_plan.fine_physical_shape),
                "wall_buffer_finest_cells": buffer,
                "shell_thickness_over_L": buffer / finest_length,
                "delta_over_L": DELTA_OVER_L,
                "delta_over_finest_cell": delta_cells,
                "finest_cell_over_delta": 1.0 / delta_cells,
                "wetted_area_lu2": area_lu2,
                "wetted_area_m2": area_m2,
                "one_finest_cell_shell_cells": area_lu2,
                "buffer_shell_cells_upper_estimate": area_lu2 * buffer,
                "estimated_peak_gib_at_943_bytes_per_cell": (
                    current_plan.total_allocated_cells * 943.0 / 2**30
                ),
                "geometry_wetted_area_lu2": float(geometry["wetted_area_lu2"]),
            }
        )

    append_record(1, plan, fine_geometry)
    if verify_masks:
        verification.append({"refinement_depth": 1, "exact_mask_built": True, "extent_match": True})

    for depth in range(2, max_depth + 1):
        margin, wake = margins[min(depth - 1, len(margins) - 1)]
        proxy = ExtentMask(tuple(int(v) for v in fine_solid.shape), lower, upper)
        plan = plan_nested_suboff_static_amr(
            plan,
            proxy,
            wall_margin=margin,
            wake_cells=wake,
        )
        lower, upper = _plan_extents(plan, center, config)
        if verify_masks and depth <= 3:
            exact_solid, exact_geometry = build_nested_fine_suboff_mask(
                plan,
                hull_type="bare_hull",
                coarse_center=center,
                config=config,
                device="cpu",
            )
            exact_lower, exact_upper = _extents(exact_solid)
            if (exact_lower, exact_upper) != (lower, upper):
                raise AssertionError("analytic nested extents differ from exact CAD regeneration")
            fine_solid = exact_solid
            fine_geometry = exact_geometry
            verification.append(
                {
                    "refinement_depth": depth,
                    "exact_mask_built": True,
                    "extent_match": True,
                    "exact_total_allocated_cells": int(plan.total_allocated_cells),
                }
            )
        else:
            # Only the scalar area is needed after the exact extent calculation.
            fine_geometry = {"wetted_area_lu2": base_area_lu2 * (2**depth) ** 2}
            fine_solid = ExtentMask(tuple(int(v) for v in plan.fine_physical_shape), lower, upper)
        append_record(depth, plan, fine_geometry)

    return {
        "hull_length_cells": hull_length,
        "root_shape_zyx": [nz, ny, nx],
        "root_allocated_cells": int(coarse_solid.numel()),
        "margins_parent_cells_and_wake": [list(pair) for pair in margins],
        "records": records,
        "extent_verification": verification,
    }


def build_cell_budget(*, verify_masks: bool = True) -> dict[str, Any]:
    minimum = [(2, 0)]
    production_l60 = [(4, 50), (4, 6), (3, 7)]
    cases = {
        "minimum_legal_margin_L60": _plan_series(
            hull_length=60,
            max_depth=8,
            margins=minimum,
            verify_masks=verify_masks,
        ),
        "minimum_legal_margin_L90": _plan_series(
            hull_length=90,
            max_depth=8,
            margins=minimum,
            verify_masks=verify_masks,
        ),
        "minimum_legal_margin_L120": _plan_series(
            hull_length=120,
            max_depth=8,
            margins=minimum,
            verify_masks=verify_masks,
        ),
        "production_like_L60": _plan_series(
            hull_length=60,
            max_depth=3,
            margins=production_l60,
            verify_masks=verify_masks,
        ),
    }
    return {
        "schema": "tensorlbm-suboff-h1-cell-budget-v1",
        "generated_at_utc": _utc_now(),
        "claim_under_test": "eight total nested hierarchy levels (root plus seven 2:1 refinements, ratio 128) and about 1e7 total cells",
        "rules": {
            "refinement_ratio": 2,
            "ghost_cells": 1,
            "minimum_legal_wall_margin_parent_cells": 2,
            "minimum_legal_wake_cells": 0,
            "planner": "tensorlbm.suboff_static_amr.plan_suboff_static_amr/plan_nested_suboff_static_amr",
            "geometry": "tensorlbm.suboff_cad.build_suboff_mask with SuboffConfig defaults",
            "budget_oriented_L60_margin_note": (
                "Margins 4/50, 4/6, 3/7 are a budget-oriented L=60 adaptation of the "
                "existing nested scripts, not a pre-existing grid-convergence sequence."
            ),
            "margin_rule_sources": [
                "benchmarks/suboff_nested_amr_history/tools/run_suboff_nested_v12_four_level_l90.sh",
                "benchmarks/suboff_nested_amr_history/tools/run_suboff_nested_v3_equivalent_level.sh",
            ],
            "deep_extent_method": (
                "Exact nonzero extents are computed from the same float32 axial-profile "
                "and radial-disk predicates as the CAD mask without materialising the "
                "3-D array; the first three levels are checked against exact mask regeneration."
            ),
        },
        "reference": {
            "hull": "SUBOFF bare hull AFF-1",
            "model_length_m": MODEL_LENGTH_M,
            "Re": REFERENCE_RE,
            "Re_recomputed_from_repository_conventions": 5.92 * 0.514444 * MODEL_LENGTH_M / 1.139e-6,
            "C_T_exp": REFERENCE_CT,
            "C_T_exp_recomputed_from_table14_force": 87.40 / (0.5 * 1000.0 * (5.92 * 0.514444) ** 2 * 5.998),
            "C_T_definition": "R_T / (0.5 * rho * V^2 * S_wetted)",
            "rho_kg_m3": 1000.0,
            "nu_m2_s": 1.139e-6,
            "speed_kn": 5.92,
            "source": "repository Table 14 transcription and frozen H1 protocol",
        },
        "cases": cases,
        "derived_findings": {
            "minimum_margin_max_depth_below_1e7": {
                name: max(
                    (record["refinement_depth"] for record in case["records"]
                     if record["cumulative_allocated_cells"] <= 10_000_000),
                    default=0,
                )
                for name, case in cases.items()
                if name.startswith("minimum_legal_margin")
            },
            "claim_total_levels": 8,
            "claim_refinement_depth": 7,
            "claim_cumulative_ratio": 128,
            "L120_eight_total_levels_cells_minimum_margin": cases["minimum_legal_margin_L120"]["records"][6][
                "cumulative_allocated_cells"
            ],
            "one_cell_shell_at_L120_eight_total_levels": cases["minimum_legal_margin_L120"]["records"][6][
                "one_finest_cell_shell_cells"
            ],
            "L120_depth8_cells_minimum_margin": cases["minimum_legal_margin_L120"]["records"][-1][
                "cumulative_allocated_cells"
            ],
            "L60_depth4_cells_minimum_margin": cases["minimum_legal_margin_L60"]["records"][3][
                "cumulative_allocated_cells"
            ],
            "one_cell_shell_at_L120_depth8": cases["minimum_legal_margin_L120"]["records"][-1][
                "one_finest_cell_shell_cells"
            ],
        },
    }


def _frontend_command(args: argparse.Namespace, root: Path) -> list[str]:
    if args.depth not in (2, 3):
        raise ValueError("the existing SUBOFF frontend supports refinement depths 2 and 3")
    nested_margin = 4
    nested_wake = 6
    deep_margin = 3 if args.depth == 3 else 0
    deep_wake = 7 if args.depth == 3 else 0
    re = args.speed_kn * 0.514444 * MODEL_LENGTH_M / args.nu_water
    command = [
        sys.executable,
        str(root / "examples" / "suboff_nested_static_amr_smoke.py"),
        "--device",
        args.device,
        "--hull-type",
        "bare_hull",
        "--nx",
        str(5 * args.hull_length),
        "--ny",
        str(args.hull_length),
        "--nz",
        str(args.hull_length),
        "--hull-length",
        str(args.hull_length),
        "--center-x-fraction",
        "0.3",
        "--speed-knots",
        str(args.speed_kn),
        "--rho-water",
        "1000.0",
        "--nu-water",
        str(args.nu_water),
        "--resolved-reynolds",
        str(re),
        "--resolved-reynolds-start",
        "100000.0" if args.ramp_steps > 0 else str(re),
        "--viscosity-ramp-start-step",
        "0",
        "--viscosity-ramp-end-step",
        str(args.ramp_steps),
        "--steps",
        str(args.steps),
        "--warmup-steps",
        str(args.warmup_steps),
        "--statistics-window-steps",
        str(args.statistics_window_steps),
        "--ramp-steps",
        str(args.ramp_steps if args.wall_ramp_steps is None else args.wall_ramp_steps),
        "--outer-wall-margin",
        "4",
        "--outer-wake-cells",
        "50",
        "--inner-wall-margin",
        str(nested_margin),
        "--inner-wake-cells",
        str(nested_wake),
        "--deep-wall-margin",
        str(deep_margin),
        "--deep-wake-cells",
        str(deep_wake),
        "--cv-margin",
        "3",
        "--aux-cv-margins",
        "2,4",
        "--interface-filter-width",
        "0",
        "--interface-filter-strength",
        "0",
        "--stress-exchange-distance",
        "1.0",
        "--collision-model",
        args.collision_model,
        "--cs-smag",
        str(args.cs_smag),
        "--ghost-interpolation",
        args.ghost_interpolation,
        "--population-storage-dtype",
        "float32",
        "--memory-bytes-per-cell",
        "1100.0",
        "--wall-law",
        "musker",
        "--sponge-width",
        str(args.sponge_width),
        "--report-interval",
        "100",
        "--wall-diagnostic-interval",
        "100",
        "--surface-force-interval",
        "10",
        "--health-interval",
        "500",
        "--checkpoint-interval",
        "1000",
        "--checkpoint",
        str(args.checkpoint),
        "--output",
        str(args.full_output),
    ]
    if args.disable_wall_stress:
        command.append("--disable-wall-stress")
    if args.regularize_restriction:
        command.append("--regularize-restriction")
    if args.enforce_transfer_positivity:
        command.append("--enforce-transfer-positivity")
    return command


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _std(values: Sequence[float]) -> float:
    center = _mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def _linear_relative_trend(steps: Sequence[int], values: Sequence[float]) -> float:
    x_mean = _mean([float(value) for value in steps])
    y_mean = _mean(values)
    denominator = sum((float(step) - x_mean) ** 2 for step in steps)
    slope = sum((float(step) - x_mean) * (value - y_mean) for step, value in zip(steps, values))
    slope /= denominator
    return abs(slope) * (len(values) - 1) / max(abs(y_mean), 1.0e-30)


def analyze_result(result: dict[str, Any], *, source_path: str | None = None) -> dict[str, Any]:
    config = result["configuration"]
    records = result["result"]["steps"]
    warmup = int(config["warmup_steps"])
    steps = int(config["steps"])
    selected = [record for record in records if int(record["step"]) > warmup]
    requested_window = int(config.get("statistics_window_steps") or 0)
    if requested_window:
        selected = selected[-requested_window:]
    if not selected:
        raise ValueError("no post-warmup force records are available")

    geometry = result["geometry"]
    finest_length = float(config["finest_hull_length_cells"])
    cad_wetted_area_m2 = float(geometry["wetted_area_lu2"]) * (MODEL_LENGTH_M / finest_length) ** 2
    case_path = Path(__file__).resolve().parents[2] / "benchmarks" / "LBM-SUBOFF-BENCH" / "case.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    wetted_area_m2 = float(case["geometry_inputs"]["experimental_table1"]["WSA_m2"])
    rho = float(config["rho_water"])
    speed_mps = float(config["speed_knots"]) * 0.514444
    denominator = 0.5 * rho * speed_mps**2 * wetted_area_m2
    ct_values = [float(record["cv_resistance_n"]) / denominator for record in selected]
    step_values = [int(record["step"]) for record in selected]
    mean_ct = _mean(ct_values)
    midpoint = len(ct_values) // 2
    first_half = _mean(ct_values[:midpoint])
    second_half = _mean(ct_values[midpoint:])
    half_difference_pct = abs(second_half - first_half) / max(abs(mean_ct), 1.0e-30) * 100.0
    trend_pct = _linear_relative_trend(step_values, ct_values) * 100.0

    block_count = min(8, len(ct_values))
    block_means = [
        _mean(ct_values[index * len(ct_values) // block_count : (index + 1) * len(ct_values) // block_count])
        for index in range(block_count)
    ]
    if block_count < 2:
        raise ValueError("at least two force blocks are required")
    ci95_pct = (
        STUDENT_T_95_DF7
        * _std(block_means)
        / math.sqrt(block_count)
        / max(abs(mean_ct), 1.0e-30)
        * 100.0
    )
    flow_through = steps * float(config["lattice_speed"]) / float(config["hull_length"])
    warmup_flow_through = warmup * float(config["lattice_speed"]) / float(config["hull_length"])
    sampling_flow_through = len(selected) * float(config["lattice_speed"]) / float(config["hull_length"])
    sample_fraction = len(selected) / steps
    stationary = (
        warmup_flow_through >= 2.0
        and sample_fraction >= 0.20
        and flow_through >= 5.0
        and half_difference_pct <= 2.0
        and trend_pct <= 1.0
        and block_count >= 8
        and ci95_pct <= 1.0
    )
    relative_error_pct = abs(mean_ct - REFERENCE_CT) / REFERENCE_CT * 100.0
    runtime = result["runtime"]
    planning = result["planning"]
    history_stride = max(1, len(selected) // 120)
    history = [
        {"step": step_values[index], "C_T": ct_values[index]}
        for index in range(0, len(selected), history_stride)
    ]
    return {
        "schema": "tensorlbm-suboff-h1-run-summary-v1",
        "generated_at_utc": _utc_now(),
        "source_path": source_path,
        "run_id": config.get("h1_run_id"),
        "status": result.get("status"),
        "physical_validation": result.get("physical_validation"),
        "configuration": {
            "hull_length_cells": int(config["hull_length"]),
            "root_shape_zyx": [int(config["nz"]), int(config["ny"]), int(config["nx"])],
            "refinement_depth": int(result["geometry"]["geometry_owner_level"]),
            "levels_including_root": int(result["geometry"]["geometry_owner_level"]) + 1,
            "speed_kn": float(config["speed_knots"]),
            "physical_Re": float(config["physical_reynolds"]),
            "resolved_Re": float(config["resolved_reynolds"]),
            "Ma": float(config["lattice_speed"]) / math.sqrt(3.0),
            "collision": config["collision_model"],
            "wall_treatment": "Reichardt wall-law shear source" if config["wall_law"] == "reichardt" else config["wall_law"],
            "steps": steps,
            "warmup_steps": warmup,
            "statistics_window_steps": len(selected),
            "ct_normalization": "R_T / (0.5 * rho * V^2 * S_wetted)",
            "wetted_area_m2": wetted_area_m2,
            "cad_wetted_area_m2": cad_wetted_area_m2,
        },
        "cell_budget": {
            "cells_total": int(planning["total_allocated_cells"]),
            "cells_by_level": [int(value) for value in planning["allocated_cells_by_level"]],
            "estimated_peak_gib": float(planning["estimated_peak_gib"]),
        },
        "cost": {
            "wall_s": float(runtime["invocation_elapsed_seconds"]),
            "s_per_step": float(runtime["seconds_per_root_step"]),
            "measured_peak_allocated_gib": runtime.get("measured_peak_allocated_gib"),
            "measured_peak_allocated_gib_by_device": runtime.get(
                "measured_peak_allocated_gib_by_device"
            ),
        },
        "statistics": {
            "C_T": mean_ct,
            "C_T_cad_area": mean_ct * wetted_area_m2 / cad_wetted_area_m2,
            "C_T_ref": REFERENCE_CT,
            "rel_err_pct": relative_error_pct,
            "within_5pct": relative_error_pct <= 5.0,
            "within_3pct": relative_error_pct <= 3.0,
            "stationary": stationary,
            "stationarity": {
                "flow_through": flow_through,
                "warmup_flow_through": warmup_flow_through,
                "sampling_flow_through": sampling_flow_through,
                "sample_fraction": sample_fraction,
                "half_window_mean_difference_pct": half_difference_pct,
                "linear_trend_over_window_pct": trend_pct,
                "ci95_pct": ci95_pct,
                "block_count": block_count,
                "block_means_C_T": block_means,
            },
        },
        "history": history,
        "diagnostics": {
            "finite": result["result"].get("finite"),
            "maximum_observed_speed": result["result"].get("maximum_observed_speed"),
            "minimum_observed_population": result["result"].get("minimum_observed_population"),
            "minimum_observed_density": result["result"].get("minimum_observed_density"),
            "maximum_observed_density": result["result"].get("maximum_observed_density"),
            "maximum_positivity_limited_fraction": result["result"].get("maximum_positivity_limited_fraction"),
            "maximum_reflux_applied_correction_fraction_by_interface": result["result"].get(
                "maximum_reflux_applied_correction_fraction_by_interface"
            ),
        },
        "raw_acceptance": {
            "status": result.get("status"),
            "admitted": result.get("acceptance", {}).get("integration_smoke_admitted"),
            "population_health_target_met": result.get("acceptance", {}).get("population_health_target_met"),
            "reflux_applied_correction_target_met": result.get("acceptance", {}).get(
                "reflux_applied_correction_target_met"
            ),
            "physical_validation": result.get("physical_validation"),
        },
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_frontend(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    args.full_output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    command = _frontend_command(args, root)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), str(root / "src"), str(root / "examples"), env.get("PYTHONPATH", "")]
    )
    completed = subprocess.run(command, cwd=root, env=env, check=False)
    if completed.returncode != 0:
        payload = {
            "schema": "tensorlbm-suboff-h1-run-summary-v1",
            "generated_at_utc": _utc_now(),
            "run_id": args.run_id,
            "status": "frontend_failed",
            "returncode": completed.returncode,
            "diagnostic_only": args.diagnostic_only,
            "accuracy_judged": False if args.diagnostic_only else None,
        }
        _write_json(args.summary_output, payload)
        return payload
    result = json.loads(args.full_output.read_text(encoding="utf-8"))
    result["configuration"]["h1_run_id"] = args.run_id
    summary = analyze_result(result, source_path=args.full_output.name)
    if args.diagnostic_only:
        summary["diagnostic_only"] = True
        summary["accuracy_judged"] = False
    _write_json(args.summary_output, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="write the exact planner cell budget")
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--skip-mask-verification", action="store_true")

    run = subparsers.add_parser("run", help="run one fixed-L depth point with the existing frontend")
    run.add_argument("--run-id", required=True)
    run.add_argument("--depth", type=int, choices=(2, 3), required=True)
    run.add_argument("--hull-length", type=int, default=60)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--speed-kn", type=float, default=5.92)
    run.add_argument("--nu-water", type=float, default=1.139e-6)
    run.add_argument("--steps", type=int, default=10000)
    run.add_argument("--warmup-steps", type=int, default=4000)
    run.add_argument("--statistics-window-steps", type=int, default=6000)
    run.add_argument("--ramp-steps", type=int, default=3000)
    run.add_argument("--wall-ramp-steps", type=int)
    run.add_argument("--collision-model", choices=("natural_kbc", "cumulant_smagorinsky"), default="natural_kbc")
    run.add_argument("--cs-smag", type=float, default=0.0)
    run.add_argument("--ghost-interpolation", choices=("injection", "trilinear"), default="trilinear")
    run.add_argument("--regularize-restriction", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--enforce-transfer-positivity", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--disable-wall-stress", action="store_true")
    run.add_argument("--sponge-width", type=int, default=18)
    run.add_argument("--diagnostic-only", action="store_true")
    run.add_argument("--full-output", type=Path, required=True)
    run.add_argument("--summary-output", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)

    analyze = subparsers.add_parser("analyze", help="recompute frozen gates from a raw frontend result")
    analyze.add_argument("result", type=Path)
    analyze.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        payload = build_cell_budget(verify_masks=not args.skip_mask_verification)
        _write_json(args.output, payload)
        print(json.dumps(payload["derived_findings"], ensure_ascii=False))
        return
    if args.command == "run":
        payload = run_frontend(args)
        print(json.dumps(payload.get("statistics", payload), ensure_ascii=False))
        if payload.get("status") == "frontend_failed":
            raise SystemExit(int(payload.get("returncode") or 1))
        return
    if args.command == "analyze":
        result = json.loads(args.result.read_text(encoding="utf-8"))
        payload = analyze_result(result, source_path=args.result.name)
        _write_json(args.output, payload)
        print(json.dumps(payload["statistics"], ensure_ascii=False))
        return
    raise AssertionError("unreachable")


if __name__ == "__main__":
    main()
