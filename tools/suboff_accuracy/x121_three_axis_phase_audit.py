#!/usr/bin/env python3
"""Three-axis lattice-phase audit of the X94 SUBOFF geometry recommendation.

X94 minimises the worst of volume, midbody-radius, and projected-area errors
on a transverse y/z phase grid while holding the longitudinal x phase at its
production value.  This audit replays the two X94 lengths that fit the local
micro-geometry budget, enumerates the full 8 x 8 x 8 phase grid at L=40/60,
and re-ranks the cross-length robust phase with all three axes free.

Only static geometry is computed.  No solver step, force history, C_T,
stationarity result, or remote job is part of this audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from tensorlbm.suboff_cad import SuboffConfig, SuboffHullType, build_suboff_mask
from tools.suboff_accuracy.x01_geometry_fidelity import (
    _SUBOFF_L_FT,
    profile_ft,
)

LANE = "X121"
LENGTHS = (40.0, 60.0)
PHASES = tuple(index / 8.0 for index in range(8))
METRICS = ("volume_ratio", "midbody_radius_ratio", "area_proj_ratio")
ALL_METRICS = METRICS + ("area_face_ratio",)
X94_PHASE = (0.0, 0.375, 0.125)
REPRO_TOL = 1.0e-12
IMPROVEMENT_MIN = 0.001
X01_JSON = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
X94_JSON = Path("docs/suboff_accuracy/X94_phase_minimax.json")
X04_JSON = Path("docs/suboff_accuracy/X04_longitudinal_phase_audit.json")
DEFAULT_OUT = Path("docs/suboff_accuracy/X121_three_axis_phase_audit.json")
DEFAULT_MD = Path("docs/suboff_accuracy/X121_three_axis_phase_audit.md")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_real(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _phase(name: str, value: Any) -> float:
    result = _finite_real(name, value)
    if not 0.0 <= result < 1.0:
        raise ValueError(f"{name} must satisfy 0 <= {name} < 1")
    return result


def _normal_weight(slope: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Vectorised reciprocal analytic-normal L1 weight."""
    slope = np.asarray(slope, dtype=np.float64)
    azimuth = np.asarray(azimuth, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        weight = np.sqrt(1.0 + slope * slope) / (np.abs(slope) + azimuth)
    return np.where(np.isfinite(slope), weight, 1.0)


def _azimuth(l1: np.ndarray, radius: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(radius > 1.0e-12, l1 / np.maximum(radius, 1.0e-30), 4.0 / math.pi)


def _production_mask(
    length: float,
    nx: int,
    ny: int,
    nz: int,
    cx: float,
    cy: float,
    cz: float,
) -> np.ndarray:
    config = SuboffConfig()
    mask, _ = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=cx,
        cy=cy,
        cz=cz,
        length=length,
        device="cpu",
        config=config,
    )
    return mask.numpy()


def measure_phase(
    length: float,
    offset_x: float,
    offset_y: float,
    offset_z: float,
    *,
    analytic_volume: float,
    analytic_area: float,
) -> dict[str, Any]:
    """Measure one three-axis phase with a vectorised exposed-face walk."""
    length = _finite_real("length", length)
    if length <= 0.0:
        raise ValueError("length must be positive")
    offset_x = _phase("offset_x", offset_x)
    offset_y = _phase("offset_y", offset_y)
    offset_z = _phase("offset_z", offset_z)
    analytic_volume = _finite_real("analytic_volume", analytic_volume)
    analytic_area = _finite_real("analytic_area", analytic_area)
    if analytic_volume <= 0.0 or analytic_area <= 0.0:
        raise ValueError("analytic references must be positive")

    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    if nx < 4 or ny < 4 or nz < 4:
        raise ValueError("length is too small for the audit grid")
    cx = 0.35 * nx + offset_x
    cy = ny / 2.0 + offset_y
    cz = nz / 2.0 + offset_z
    config = SuboffConfig()
    radius = config.r_over_l * length

    solid = _production_mask(length, nx, ny, nz, cx, cy, cz)
    counts = solid.sum(axis=(0, 1), dtype=np.int64)
    solid_columns = np.flatnonzero(counts)
    if solid_columns.size == 0:
        raise ValueError("empty hull mask")

    x_bow = cx - length / 2.0
    x_index = np.arange(nx, dtype=np.float64)
    xi = (x_index - x_bow) / length
    rho, slope_ft = profile_ft(xi * _SUBOFF_L_FT)
    analytic_radius = rho * radius
    slope = slope_ft * config.r_over_l * _SUBOFF_L_FT
    xi_half = (x_index + 0.5 - x_bow) / length
    _, slope_half_ft = profile_ft(xi_half * _SUBOFF_L_FT)
    slope_half = slope_half_ft * config.r_over_l * _SUBOFF_L_FT

    dy = np.arange(ny, dtype=np.float64) - cy
    dz = np.arange(nz, dtype=np.float64) - cz
    radius_cell = np.sqrt(dy[None, :] ** 2 + dz[:, None] ** 2)
    l1_cell = np.abs(dy)[None, :] + np.abs(dz)[:, None]
    dy_face = dy + 0.5
    dz_face = dz + 0.5
    radius_yface = np.sqrt(dy_face[None, :] ** 2 + dz[:, None] ** 2)[:, :-1]
    l1_yface = (np.abs(dy_face)[None, :] + np.abs(dz)[:, None])[:, :-1]
    radius_zface = np.sqrt(dy[None, :] ** 2 + dz_face[:, None] ** 2)[:-1, :]
    l1_zface = (np.abs(dy)[None, :] + np.abs(dz_face)[:, None])[:-1, :]
    azimuth_cell = _azimuth(l1_cell, radius_cell)
    azimuth_yface = _azimuth(l1_yface, radius_yface)
    azimuth_zface = _azimuth(l1_zface, radius_zface)

    exposed_y = solid[:, :-1, :] != solid[:, 1:, :]
    exposed_z = solid[:-1, :, :] != solid[1:, :, :]
    exposed_x = solid[:, :, :-1] != solid[:, :, 1:]
    lateral_faces = int(np.count_nonzero(exposed_y) + np.count_nonzero(exposed_z))
    axial_faces = int(np.count_nonzero(exposed_x))

    weight_y = _normal_weight(slope[None, None, :], azimuth_yface[:, :, None])
    weight_z = _normal_weight(slope[None, None, :], azimuth_zface[:, :, None])
    weight_x = _normal_weight(slope_half[:-1][None, None, :], azimuth_cell[:, :, None])
    projected_area = float(
        np.sum(weight_y[exposed_y], dtype=np.float64)
        + np.sum(weight_z[exposed_z], dtype=np.float64)
        + np.sum(weight_x[exposed_x], dtype=np.float64)
    )

    cells = int(counts.sum())
    mid_columns = np.flatnonzero(
        np.isclose(analytic_radius, radius, rtol=0.0, atol=1.0e-9 * max(radius, 1.0))
    )
    if mid_columns.size == 0:
        raise ValueError("no parallel-midbody columns")
    equivalent_radii = np.sqrt(counts[mid_columns] / math.pi)
    midbody_radius_ratio = float(np.mean(equivalent_radii) / radius)
    face_count = lateral_faces + axial_faces

    row: dict[str, Any] = {
        "length_lu": float(length),
        "offset_x": float(offset_x),
        "offset_y": float(offset_y),
        "offset_z": float(offset_z),
        "cells": cells,
        "volume_ratio": float(cells / analytic_volume),
        "midbody_radius_ratio": midbody_radius_ratio,
        "area_proj_ratio": float(projected_area / analytic_area),
        "area_face_ratio": float(face_count / analytic_area),
        "faces_lateral": lateral_faces,
        "faces_axial": axial_faces,
    }
    errors = {metric: abs(float(row[metric]) - 1.0) for metric in METRICS}
    row["abs_errors"] = errors
    row["worst_error"] = max(errors.values())
    row["dominant_metric"] = max(METRICS, key=lambda metric: (errors[metric], metric))
    return row


def _phase3(row: dict[str, Any]) -> tuple[float, float, float]:
    return float(row["offset_x"]), float(row["offset_y"]), float(row["offset_z"])


def _phase2(row: dict[str, Any]) -> tuple[float, float]:
    return float(row["offset_y"]), float(row["offset_z"])


def _validate_grid(rows: Iterable[dict[str, Any]], *, axes: int) -> list[dict[str, Any]]:
    materialized = list(rows)
    if not materialized:
        raise ValueError("phase grid must not be empty")
    phase_fn = _phase3 if axes == 3 else _phase2
    phases = [phase_fn(row) for row in materialized]
    if len(set(phases)) != len(phases):
        raise ValueError("phase grid contains duplicate phases")
    if any(float(row["length_lu"]) != float(materialized[0]["length_lu"]) for row in materialized):
        raise ValueError("phase grid mixes lengths")
    for row in materialized:
        for metric in ALL_METRICS:
            if not math.isfinite(float(row[metric])):
                raise ValueError("phase grid contains non-finite metrics")
        if not math.isfinite(float(row["worst_error"])):
            raise ValueError("phase grid contains non-finite worst_error")
    return materialized


def summarize_length(rows_two: list[dict[str, Any]], rows_three: list[dict[str, Any]]) -> dict[str, Any]:
    rows_two = _validate_grid(rows_two, axes=2)
    rows_three = _validate_grid(rows_three, axes=3)
    if {_phase2(row) for row in rows_two} != {
        (_phase3(row)[1], _phase3(row)[2]) for row in rows_three if _phase3(row)[0] == 0.0
    }:
        raise ValueError("two-axis grid must equal the x=0 slice of the three-axis grid")

    best_two = min(rows_two, key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), _phase2(row)))
    best_three = min(
        rows_three,
        key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), _phase3(row)),
    )
    improvement = float(best_two["worst_error"] - best_three["worst_error"])
    return {
        "length_lu": float(rows_three[0]["length_lu"]),
        "two_axis_best_phase": [0.0, *_phase2(best_two)],
        "two_axis_best_worst_error": best_two["worst_error"],
        "two_axis_best_abs_errors": best_two["abs_errors"],
        "three_axis_best_phase": list(_phase3(best_three)),
        "three_axis_best_worst_error": best_three["worst_error"],
        "three_axis_best_abs_errors": best_three["abs_errors"],
        "improvement_from_two_axis": improvement,
        "improvement_percentage_points": 100.0 * improvement,
        "phase_changed": list(_phase3(best_three)) != [0.0, *_phase2(best_two)],
        "magnitude_gate": bool(improvement >= IMPROVEMENT_MIN),
        "two_axis_joint_pass_count": sum(bool(row["worst_error"] <= 0.01) for row in rows_two),
        "three_axis_joint_pass_count": sum(bool(row["worst_error"] <= 0.01) for row in rows_three),
    }


def robust_phase_summary(
    grids: dict[str, list[dict[str, Any]]],
    *,
    reference_phase: tuple[float, float, float] = X94_PHASE,
) -> dict[str, Any]:
    lookups = {key: {_phase3(row): row for row in _validate_grid(rows, axes=3)} for key, rows in grids.items()}
    phases = sorted(lookups[next(iter(lookups))])
    if any(set(lookup) != set(phases) for lookup in lookups.values()):
        raise ValueError("all length grids must share the same three-axis phase set")
    best_by_length = {
        key: min(lookups[key].values(), key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), _phase3(row)))
        for key in lookups
    }
    candidates: list[dict[str, Any]] = []
    for phase in phases:
        rows = [lookups[key][phase] for key in sorted(lookups)]
        regrets = {
            key: float(lookups[key][phase]["worst_error"] - best_by_length[key]["worst_error"])
            for key in sorted(lookups)
        }
        candidates.append(
            {
                "phase": list(phase),
                "worst_error_across_lengths": max(float(row["worst_error"]) for row in rows),
                "mean_worst_error": float(np.mean([row["worst_error"] for row in rows])),
                "max_regret": max(regrets.values()),
                "regret_by_length": regrets,
                "worst_error_by_length": {key: float(lookups[key][phase]["worst_error"]) for key in sorted(lookups)},
            }
        )
    best_absolute = min(
        candidates,
        key=lambda row: (row["worst_error_across_lengths"], row["mean_worst_error"], row["phase"]),
    )
    best_regret = min(
        candidates,
        key=lambda row: (row["max_regret"], row["mean_worst_error"], row["phase"]),
    )
    reference = next((row for row in candidates if tuple(row["phase"]) == reference_phase), None)
    if reference is None:
        raise ValueError("reference phase is absent from the three-axis grid")
    ranked = sorted(
        candidates,
        key=lambda row: (row["worst_error_across_lengths"], row["mean_worst_error"], row["phase"]),
    )
    return {
        "best_by_absolute_worst_error": best_absolute,
        "best_by_max_regret": best_regret,
        "x94_reference_phase": list(reference_phase),
        "x94_reference_candidate": reference,
        "x94_reference_rank_absolute_worst_error": ranked.index(reference) + 1,
        "improvement_vs_x94": float(reference["worst_error_across_lengths"] - best_absolute["worst_error_across_lengths"]),
        "phase_changed_from_x94": best_absolute["phase"] != list(reference_phase),
        "candidates": candidates,
    }


def _relative_difference(measured: float, reference: float) -> float:
    return abs(float(measured) / float(reference) - 1.0)


def _scientific_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in audit.items() if key != "generated_at"}


def compare_evidence(audit: dict[str, Any], path: Path) -> dict[str, Any]:
    stored = json.loads(path.read_text(encoding="utf-8"))
    measured_payload = _scientific_payload(audit)
    stored_payload = _scientific_payload(stored)
    return {
        "passed": measured_payload == stored_payload,
        "same_keys": set(measured_payload) == set(stored_payload),
        "stored_schema": stored.get("schema"),
        "measured_schema": audit.get("schema"),
    }


def run_audit() -> dict[str, Any]:
    x01 = json.loads(X01_JSON.read_text(encoding="utf-8"))
    x94 = json.loads(X94_JSON.read_text(encoding="utf-8"))
    x04 = json.loads(X04_JSON.read_text(encoding="utf-8"))
    ladder = {float(row["length_lu"]): row for row in x01["voxel_ladder"]}

    grids_two: dict[str, list[dict[str, Any]]] = {}
    grids_three: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    replay_differences: list[dict[str, Any]] = []
    for length in LENGTHS:
        ref = ladder[length]
        rows_three = [
            measure_phase(
                length,
                offset_x,
                offset_y,
                offset_z,
                analytic_volume=float(ref["volume_analytic_lu3"]),
                analytic_area=float(ref["area_analytic_lu2"]),
            )
            for offset_x in PHASES
            for offset_y in PHASES
            for offset_z in PHASES
        ]
        rows_two = [row for row in rows_three if row["offset_x"] == 0.0]
        key = f"L{int(length)}"
        grids_two[key] = rows_two
        grids_three[key] = rows_three
        summaries.append(summarize_length(rows_two, rows_three))

        archived = x94["phase_grids"][key]
        measured_by_phase = {_phase2(row): row for row in rows_two}
        for reference_row in archived:
            phase = _phase2(reference_row)
            measured = measured_by_phase[phase]
            for metric in ALL_METRICS:
                replay_differences.append(
                    {
                        "length_lu": float(length),
                        "phase": [0.0, *phase],
                        "metric": metric,
                        "x94": float(reference_row[metric]),
                        "x121": float(measured[metric]),
                        "relative_difference": _relative_difference(measured[metric], reference_row[metric]),
                    }
                )

    max_replay_difference = max(row["relative_difference"] for row in replay_differences)
    x04_by_phase = {_phase3(row): row for row in grids_three["L40"]}
    x04_differences: list[dict[str, Any]] = []
    for reference_row in x04["full_grid_L40"]:
        phase = (
            float(reference_row["offset_x"]),
            float(reference_row["offset_y"]),
            float(reference_row["offset_z"]),
        )
        measured = x04_by_phase[phase]
        for metric in ("volume_ratio", "area_proj_ratio", "area_face_ratio"):
            x04_differences.append(
                {
                    "phase": list(phase),
                    "metric": metric,
                    "x04": float(reference_row[metric]),
                    "x121": float(measured[metric]),
                    "relative_difference": _relative_difference(measured[metric], reference_row[metric]),
                }
            )
    max_x04_difference = max(row["relative_difference"] for row in x04_differences)
    worst_replay = sorted(replay_differences, key=lambda row: row["relative_difference"], reverse=True)[:8]
    robust = robust_phase_summary(grids_three)
    all_rows = [row for rows in grids_three.values() for row in rows]
    gates = {
        "x94_reproduction": bool(max_replay_difference <= REPRO_TOL),
        "x04_reproduction": bool(max_x04_difference <= REPRO_TOL),
        "grid_completeness": bool(
            sum(len(rows) for rows in grids_two.values()) == 128
            and sum(len(rows) for rows in grids_three.values()) == 1024
            and all(len({_phase3(row) for row in rows}) == 512 for rows in grids_three.values())
        ),
        "all_finite": bool(
            all(math.isfinite(float(row[metric])) for row in all_rows for metric in ALL_METRICS)
            and all(math.isfinite(float(row["worst_error"])) for row in all_rows)
        ),
        "two_length_improvement": bool(all(row["magnitude_gate"] for row in summaries)),
        "two_length_phase_change": bool(all(row["phase_changed"] for row in summaries)),
        "robust_phase_change": bool(robust["phase_changed_from_x94"]),
        "robust_improvement": bool(robust["improvement_vs_x94"] >= IMPROVEMENT_MIN),
    }
    acceptance_supported = all(gates.values())
    return {
        "schema": "suboff-acc/x121-three-axis-phase-audit/v1",
        "lane": LANE,
        "source": {
            "x01_path": str(X01_JSON),
            "x01_sha256": _sha256(X01_JSON),
            "x94_path": str(X94_JSON),
            "x94_sha256": _sha256(X94_JSON),
            "x04_path": str(X04_JSON),
            "x04_sha256": _sha256(X04_JSON),
        },
        "method": {
            "phase_values": list(PHASES),
            "lengths": list(LENGTHS),
            "objective_metrics": list(METRICS),
            "reproduction_metrics": list(ALL_METRICS),
            "objective": "max absolute relative error over volume_ratio, midbody_radius_ratio, area_proj_ratio",
            "two_axis_definition": "x=0 slice of the full three-axis grid",
            "three_axis_definition": "all 512 phases on the 8x8x8 grid at each length",
            "reproduction_tolerance": REPRO_TOL,
            "improvement_min": IMPROVEMENT_MIN,
            "mask_path": "production build_suboff_mask bare-hull path",
            "analytic_reference": "X01 archived analytic area and volume at the same lattice length",
        },
        "independence_limitations": [
            "Same executor; no second model or external reviewer has repeated this audit.",
            "The production mask builder and X01 analytic profile/reference are shared inputs.",
            "The finite 8-level phase grid does not prove a continuous global optimum.",
            "Geometry ratios are not hydrodynamic C_T error estimates.",
        ],
        "reproduction": {
            "row_count": len(replay_differences) // len(ALL_METRICS),
            "metric_count": len(replay_differences),
            "max_relative_difference": max_replay_difference,
            "tolerance": REPRO_TOL,
            "worst_cases": worst_replay,
        },
        "x04_reproduction": {
            "row_count": len(x04_differences) // 3,
            "metric_count": len(x04_differences),
            "max_relative_difference": max_x04_difference,
            "tolerance": REPRO_TOL,
        },
        "predeclared_result": {
            "lengths_with_improvement": [row["length_lu"] for row in summaries if row["improvement_from_two_axis"] > 0.0],
            "lengths_meeting_magnitude": [row["length_lu"] for row in summaries if row["magnitude_gate"]],
            "lengths_missing_magnitude": [row["length_lu"] for row in summaries if not row["magnitude_gate"]],
            "all_lengths_changed_phase": all(row["phase_changed"] for row in summaries),
            "robust_phase_supported": bool(robust["phase_changed_from_x94"] and robust["improvement_vs_x94"] >= IMPROVEMENT_MIN),
        },
        "two_axis_grids": grids_two,
        "three_axis_grids": grids_three,
        "summaries": summaries,
        "robust_phase": robust,
        "gates": gates,
        "acceptance_supported": acceptance_supported,
        "hypothesis_supported": acceptance_supported,
        "disposition": (
            "request changes to X94 phase recommendation: its minimax and robust phases are conditional on x=0"
            if acceptance_supported
            else (
                "partial support: the three-axis robust phase improves on X94, but the predeclared per-length magnitude is falsified at L=60"
                if robust["phase_changed_from_x94"] and robust["improvement_vs_x94"] >= IMPROVEMENT_MIN
                else "X94 three-axis challenge not supported; retain the two-axis recommendation within its stated scope"
            )
        ),
        "solver_steps": 0,
        "remote_jobs": 0,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    summaries = audit["summaries"]
    robust = audit["robust_phase"]
    lines = [
        "# X121 — three-axis phase completeness audit of X94",
        "",
        "## Scope and independence",
        "",
        "- Replayed the X94 y/z grids at L=40 and L=60 with an independent vectorised exposed-face walk.",
        "- Enumerated all 512 three-axis phases at each length; the x=0 slice is the X94 two-axis grid.",
        "- Shared inputs: production bare-hull mask builder and X01 analytic area/volume/profile.",
        "- No solver step, force history, C_T, stationarity result, or remote job was used.",
        "",
        "## Reproduction",
        "",
        f"- X94 phase rows reproduced: {audit['reproduction']['row_count']}.",
        f"- Maximum relative difference: {audit['reproduction']['max_relative_difference']:.3e} (gate {REPRO_TOL:.0e}).",
        f"- Three-axis rows: {sum(len(rows) for rows in audit['three_axis_grids'].values())}.",
        f"- X04 L=40 three-axis rows reproduced: {audit['x04_reproduction']['row_count']}; maximum relative difference "
        f"{audit['x04_reproduction']['max_relative_difference']:.3e}.",
        "",
        "## Per-length minimax result",
        "",
        "| L | X94 2D best (x,y,z) | 2D worst | 3D best (x,y,z) | 3D worst | improvement | phase changed |",
        "|---:|---|---:|---|---:|---:|---|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['length_lu']:.0f} | {tuple(row['two_axis_best_phase'])} | "
            f"{row['two_axis_best_worst_error']:.9f} | {tuple(row['three_axis_best_phase'])} | "
            f"{row['three_axis_best_worst_error']:.9f} | {row['improvement_from_two_axis']:.9f} | "
            f"{row['phase_changed']} |"
        )
    missing = audit["predeclared_result"]["lengths_missing_magnitude"]
    lines.extend(
        [
            "",
            "## Predeclared magnitude result",
            "",
            f"- Lengths meeting the predeclared 0.001 improvement gate: {audit['predeclared_result']['lengths_meeting_magnitude']}.",
            f"- Lengths missing that gate: {missing}.",
            f"- Robust-phase challenge supported: {audit['predeclared_result']['robust_phase_supported']}.",
            "- The original acceptance is not met when any listed length misses the gate; no threshold was changed after inspection.",
            "",
            "## Cross-length robust phase",
            "",
            f"- X94 reference phase: {tuple(robust['x94_reference_phase'])}; rank among 512 three-axis candidates: "
            f"{robust['x94_reference_rank_absolute_worst_error']}.",
            f"- Best three-axis phase by absolute worst error: {tuple(robust['best_by_absolute_worst_error']['phase'])}.",
            f"- Best three-axis phase by maximum regret: {tuple(robust['best_by_max_regret']['phase'])}.",
            f"- Worst-error improvement versus X94: {robust['improvement_vs_x94']:.9f}.",
            "",
            "## Gates",
            "",
        ]
    )
    for name, passed in audit["gates"].items():
        lines.append(f"- `{name}`: {passed}.")
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            f"- Disposition: {audit['disposition']}.",
            "- The result challenges completeness of the X94 recommendation, not its arithmetic on the frozen y/z grid.",
            "- A best sampled phase is not proven to be the continuous global optimum.",
            "- No hydrodynamic improvement is claimed; a solver experiment would be required to translate geometry changes into C_T.",
            "- Status: pending independent review.",
            "",
            "## Reproduction commands",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x121_three_axis_phase_audit.py --out docs/suboff_accuracy/X121_three_axis_phase_audit.json --md docs/suboff_accuracy/X121_three_axis_phase_audit.md",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x121_three_axis_phase_audit.py --check",
            "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x121_test_three_axis_phase_audit.py",
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    audit = run_audit()
    if args.check:
        comparison = compare_evidence(audit, args.out)
        print(json.dumps(comparison, ensure_ascii=False))
        return 0 if comparison["passed"] else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(audit, args.md)
    print(json.dumps({"passed": audit["acceptance_supported"], "gates": audit["gates"]}, ensure_ascii=False))
    return 0 if audit["acceptance_supported"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
