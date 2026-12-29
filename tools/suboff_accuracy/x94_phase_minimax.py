#!/usr/bin/env python3
"""X94 - robust multi-objective transverse-phase audit for the SUBOFF hull.

X01 recommended a quarter-cell diagonal axis phase from four diagonal samples.
X91 showed that this recommendation is not the per-metric optimum on a full
8 x 8 grid at L=40 and L=120.  This tool asks the remaining decision question:
can one transverse phase control displacement, midbody radius, and normal-
corrected wetted area at the same time, and is that choice robust across hull
resolution?

The measurement kernel below is implemented independently of X91.  It shares
only the production bare-hull mask, the analytic profile derivative, and the
archived analytic area/volume references.  No solver step, force history,
C_T, stationarity result, or remote job is used.

Usage::

    PYTHONPATH=src:. python3 tools/suboff_accuracy/x94_phase_minimax.py \
        --out docs/suboff_accuracy/X94_phase_minimax.json \
        --md docs/suboff_accuracy/X94_phase_minimax.md
    PYTHONPATH=src:. python3 tools/suboff_accuracy/x94_phase_minimax.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from tensorlbm.suboff_cad import (
    _SUBOFF_L_FT,
    SuboffConfig,
    SuboffHullType,
    build_suboff_mask,
)
from tools.suboff_accuracy.x01_geometry_fidelity import profile_ft

LANE = "X94"
TASK_KEY = "theme-suboff-1229-2051-89"
LENGTHS = (40.0, 60.0, 120.0, 180.0, 240.0)
PHASES = tuple(i / 8.0 for i in range(8))
BASELINE_PHASE = (0.25, 0.25)
METRICS = ("volume_ratio", "midbody_radius_ratio", "area_proj_ratio")
ALL_METRICS = METRICS + ("area_face_ratio",)
X01_JSON = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
X91_JSON = Path("docs/suboff_accuracy/X91_phase_audit.json")
REPRO_TOL = 1e-12
COUNTEREXAMPLE_MIN_LENGTHS = 3
IMPROVEMENT_MIN = 0.001
IMPROVEMENT_MIN_LENGTHS = 2
JOINT_TOL = 0.01


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normal_weight(slope: float, azimuth: np.ndarray) -> np.ndarray:
    """Reciprocal analytic-normal L1 weight for one exposed voxel face."""
    if not math.isfinite(slope):
        return np.ones_like(azimuth)
    return math.sqrt(1.0 + slope * slope) / (abs(slope) + azimuth)


def _azimuth(l1: np.ndarray, radius: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(radius > 1e-12, l1 / np.maximum(radius, 1e-30), 4.0 / math.pi)


def _production_mask(length: float, nx: int, ny: int, nz: int, cx: float, cy: float, cz: float) -> np.ndarray:
    cfg = SuboffConfig()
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
        config=cfg,
    )
    return mask.numpy()


def measure_phase(
    length: float,
    offset_y: float,
    offset_z: float,
    *,
    analytic_volume: float,
    analytic_area: float,
) -> dict[str, Any]:
    """Measure one y/z axis phase with an independent exposed-face walk."""
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("length must be finite and positive")
    if not (math.isfinite(offset_y) and math.isfinite(offset_z)):
        raise ValueError("axis phases must be finite")
    if not (math.isfinite(analytic_volume) and analytic_volume > 0.0):
        raise ValueError("analytic volume must be finite and positive")
    if not (math.isfinite(analytic_area) and analytic_area > 0.0):
        raise ValueError("analytic area must be finite and positive")

    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    cx = 0.35 * nx
    cy = ny / 2.0 + offset_y
    cz = nz / 2.0 + offset_z
    cfg = SuboffConfig()
    radius = cfg.r_over_l * length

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
    slope = slope_ft * cfg.r_over_l * _SUBOFF_L_FT
    xi_half = (x_index + 0.5 - x_bow) / length
    _, slope_half_ft = profile_ft(xi_half * _SUBOFF_L_FT)
    slope_half = slope_half_ft * cfg.r_over_l * _SUBOFF_L_FT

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

    lateral_faces = 0
    axial_faces = 0
    projected_area = 0.0
    x_lo = max(0, int(solid_columns[0]) - 1)
    x_hi = min(nx - 1, int(solid_columns[-1]) + 1)
    for x in range(x_lo, x_hi + 1):
        section = solid[:, :, x]
        for left, right, azimuth in (
            (section[:, :-1], section[:, 1:], azimuth_yface),
            (section[:-1, :], section[1:, :], azimuth_zface),
        ):
            exposed = left != right
            count = int(np.count_nonzero(exposed))
            if count:
                lateral_faces += count
                projected_area += float(
                    np.sum(_normal_weight(float(slope[x]), azimuth[exposed]), dtype=np.float64)
                )
        if x + 1 < nx:
            exposed = section != solid[:, :, x + 1]
            count = int(np.count_nonzero(exposed))
            if count:
                axial_faces += count
                projected_area += float(
                    np.sum(
                        _normal_weight(float(slope_half[x]), azimuth_cell[exposed]),
                        dtype=np.float64,
                    )
                )

    cells = int(counts.sum())
    mid_columns = np.flatnonzero(
        np.isclose(analytic_radius, radius, rtol=0.0, atol=1e-9 * max(radius, 1.0))
    )
    mid_columns = mid_columns[(mid_columns >= x_lo) & (mid_columns <= x_hi)]
    if mid_columns.size == 0:
        raise ValueError("no parallel-midbody columns")
    equivalent_radii = np.sqrt(counts[mid_columns] / math.pi)
    midbody_radius_ratio = float(np.mean(equivalent_radii) / radius)
    face_count = lateral_faces + axial_faces

    row: dict[str, Any] = {
        "length_lu": float(length),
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
    row["joint_pass"] = bool(row["worst_error"] <= JOINT_TOL)
    return row


def _phase(row: dict[str, Any]) -> tuple[float, float]:
    return float(row["offset_y"]), float(row["offset_z"])


def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    a_errors = a["abs_errors"]
    b_errors = b["abs_errors"]
    no_worse = all(a_errors[m] <= b_errors[m] for m in METRICS)
    strictly_better = any(a_errors[m] < b_errors[m] for m in METRICS)
    return no_worse and strictly_better


def pareto_frontier(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the nondominated set for the three normalized geometry errors."""
    materialized = list(rows)
    frontier = [row for row in materialized if not any(_dominates(other, row) for other in materialized)]
    return sorted(frontier, key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), _phase(row)))


def _baseline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matches = [row for row in rows if _phase(row) == BASELINE_PHASE]
    if len(matches) != 1:
        raise ValueError("baseline phase must occur exactly once")
    return matches[0]


def summarize_length(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = _baseline(rows)
    best = min(rows, key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), _phase(row)))
    frontier = pareto_frontier(rows)
    improvement = float(baseline["worst_error"] - best["worst_error"])
    per_metric = {}
    for metric in METRICS:
        metric_best = min(rows, key=lambda row: (row["abs_errors"][metric], _phase(row)))
        per_metric[metric] = {
            "best_phase": list(_phase(metric_best)),
            "best_abs_error": metric_best["abs_errors"][metric],
            "baseline_abs_error": baseline["abs_errors"][metric],
        }
    return {
        "length_lu": float(rows[0]["length_lu"]),
        "baseline_phase": list(BASELINE_PHASE),
        "baseline_worst_error": baseline["worst_error"],
        "baseline_dominant_metric": baseline["dominant_metric"],
        "baseline_abs_errors": baseline["abs_errors"],
        "best_phase": list(_phase(best)),
        "best_worst_error": best["worst_error"],
        "best_dominant_metric": best["dominant_metric"],
        "best_abs_errors": best["abs_errors"],
        "improvement": improvement,
        "improvement_percentage_points": 100.0 * improvement,
        "counterexample": bool(improvement > REPRO_TOL),
        "magnitude_gate": bool(improvement >= IMPROVEMENT_MIN),
        "joint_pass_count": sum(bool(row["joint_pass"]) for row in rows),
        "joint_pass_phases": [list(_phase(row)) for row in rows if row["joint_pass"]],
        "pareto_count": len(frontier),
        "pareto_phases": [list(_phase(row)) for row in frontier],
        "per_metric_best": per_metric,
    }


def robust_phase_summary(grids: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Rank phases by worst error and worst regret across all five lengths."""
    lookups = {key: {_phase(row): row for row in rows} for key, rows in grids.items()}
    phases = sorted(lookups[next(iter(lookups))])
    if any(set(lookup) != set(phases) for lookup in lookups.values()):
        raise ValueError("all length grids must share the same phase set")
    best_by_length = {
        key: min(rows, key=lambda row: (row["worst_error"], sum(row["abs_errors"].values()), _phase(row)))
        for key, rows in grids.items()
    }
    candidates = []
    for phase in phases:
        rows = [lookups[key][phase] for key in sorted(lookups)]
        worst_error = max(row["worst_error"] for row in rows)
        mean_worst = float(np.mean([row["worst_error"] for row in rows]))
        regrets = {
            key: lookups[key][phase]["worst_error"] - best_by_length[key]["worst_error"]
            for key in sorted(lookups)
        }
        candidates.append(
            {
                "phase": list(phase),
                "worst_error_across_lengths": worst_error,
                "mean_worst_error": mean_worst,
                "max_regret": max(regrets.values()),
                "regret_by_length": regrets,
                "worst_error_by_length": {key: lookups[key][phase]["worst_error"] for key in sorted(lookups)},
            }
        )
    best_absolute = min(candidates, key=lambda row: (row["worst_error_across_lengths"], row["mean_worst_error"], row["phase"]))
    best_regret = min(candidates, key=lambda row: (row["max_regret"], row["mean_worst_error"], row["phase"]))
    baseline = next(row for row in candidates if tuple(row["phase"]) == BASELINE_PHASE)
    baseline_rank_absolute = sorted(candidates, key=lambda row: (row["worst_error_across_lengths"], row["mean_worst_error"], row["phase"])).index(baseline) + 1
    baseline_rank_regret = sorted(candidates, key=lambda row: (row["max_regret"], row["mean_worst_error"], row["phase"])).index(baseline) + 1
    return {
        "best_by_absolute_worst_error": best_absolute,
        "best_by_max_regret": best_regret,
        "baseline": baseline,
        "baseline_rank_absolute_worst_error": baseline_rank_absolute,
        "baseline_rank_max_regret": baseline_rank_regret,
        "candidates": candidates,
    }


def _relative_difference(measured: float, reference: float) -> float:
    return abs(measured / reference - 1.0)


def _scientific_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in audit.items() if key != "generated_at"}


def compare_evidence(audit: dict[str, Any], path: Path) -> dict[str, Any]:
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {
        "passed": _scientific_payload(audit) == _scientific_payload(stored),
        "stored_schema": stored.get("schema"),
        "measured_schema": audit.get("schema"),
        "same_keys": set(_scientific_payload(audit)) == set(_scientific_payload(stored)),
    }


def run_audit() -> dict[str, Any]:
    archive = json.loads(X01_JSON.read_text(encoding="utf-8"))
    x91 = json.loads(X91_JSON.read_text(encoding="utf-8"))
    archive_ladder = {float(row["length_lu"]): row for row in archive["voxel_ladder"]}

    grids: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    reproduction_differences: list[dict[str, Any]] = []
    for length in LENGTHS:
        ref = archive_ladder[length]
        rows = [
            measure_phase(
                length,
                offset_y,
                offset_z,
                analytic_volume=float(ref["volume_analytic_lu3"]),
                analytic_area=float(ref["area_analytic_lu2"]),
            )
            for offset_y in PHASES
            for offset_z in PHASES
        ]
        key = f"L{int(length)}"
        grids[key] = rows
        summaries.append(summarize_length(rows))
        if key in x91["phase_grids"]:
            measured_by_phase = {_phase(row): row for row in rows}
            for reference_row in x91["phase_grids"][key]:
                phase = (float(reference_row["offset_y"]), float(reference_row["offset_z"]))
                measured = measured_by_phase[phase]
                for metric in ALL_METRICS:
                    reproduction_differences.append(
                        {
                            "length_lu": length,
                            "phase": list(phase),
                            "metric": metric,
                            "x91": float(reference_row[metric]),
                            "x94": float(measured[metric]),
                            "relative_difference": _relative_difference(
                                float(measured[metric]), float(reference_row[metric])
                            ),
                        }
                    )

    max_reproduction_difference = max(row["relative_difference"] for row in reproduction_differences)
    counterexample_lengths = [row["length_lu"] for row in summaries if row["counterexample"]]
    magnitude_lengths = [row["length_lu"] for row in summaries if row["magnitude_gate"]]
    no_joint_low_resolution = all(
        next(row for row in summaries if row["length_lu"] == length)["joint_pass_count"] == 0
        for length in (40.0, 60.0)
    )
    robust = robust_phase_summary(grids)
    gates = {
        "x91_reproduction": bool(
            len(reproduction_differences) == 128 * len(ALL_METRICS)
            and max_reproduction_difference <= REPRO_TOL
        ),
        "grid_completeness": bool(
            all(len(rows) == len(PHASES) ** 2 for rows in grids.values())
            and sum(len(rows) for rows in grids.values()) == 320
        ),
        "counterexample_length_count": bool(len(counterexample_lengths) >= COUNTEREXAMPLE_MIN_LENGTHS),
        "magnitude_length_count": bool(len(magnitude_lengths) >= IMPROVEMENT_MIN_LENGTHS),
        "no_joint_pass_L40_L60": bool(no_joint_low_resolution),
        "all_finite": bool(
            all(
                math.isfinite(float(row[metric]))
                for rows in grids.values()
                for row in rows
                for metric in ALL_METRICS
            )
        ),
    }
    acceptance_gates = {
        "x91_reproduction": gates["x91_reproduction"],
        "grid_completeness": gates["grid_completeness"],
        "counterexample_length_count": gates["counterexample_length_count"],
        "magnitude_length_count": gates["magnitude_length_count"],
        "all_finite": gates["all_finite"],
    }
    acceptance_supported = all(acceptance_gates.values())
    hypothesis_supported = all(gates.values())
    if hypothesis_supported:
        disposition = "request changes to the universal quarter-cell recommendation; use length-specific minimax phases"
    elif acceptance_supported:
        disposition = "request changes to the universal quarter-cell recommendation; low-resolution joint-pass prediction falsified"
    else:
        disposition = "quarter-cell recommendation not fully falsified; inspect failed acceptance gates"
    return {
        "schema": "suboff-acc/x94-phase-minimax/v1",
        "lane": LANE,
        "task_key": TASK_KEY,
        "source": {
            "x01_path": str(X01_JSON),
            "x01_sha256": _sha256(X01_JSON),
            "x91_path": str(X91_JSON),
            "x91_sha256": _sha256(X91_JSON),
        },
        "method": {
            "phase_values": list(PHASES),
            "lengths": list(LENGTHS),
            "baseline_phase": list(BASELINE_PHASE),
            "objective_metrics": list(METRICS),
            "reproduction_metrics": list(ALL_METRICS),
            "objective": "minimize max(abs(ratio - 1)) over volume, midbody radius, and projected area",
            "pareto_rule": "minimize all three absolute errors; one strict improvement required for dominance",
            "joint_pass_tolerance": JOINT_TOL,
            "reproduction_tolerance": REPRO_TOL,
            "counterexample_min_lengths": COUNTEREXAMPLE_MIN_LENGTHS,
            "improvement_min": IMPROVEMENT_MIN,
            "improvement_min_lengths": IMPROVEMENT_MIN_LENGTHS,
            "mask_path": "production build_suboff_mask bare-hull path",
            "analytic_reference": "X01 archived analytic area and volume; shared profile_ft derivative",
        },
        "independence_limitations": [
            "Same implementing agent; no second model or external reviewer has repeated the audit.",
            "Production mask construction, analytic profile derivative, and analytic area/volume references are shared with X01/X91.",
            "The exposed-face measurement and minimax/Pareto analysis are implemented independently of X91.",
            "No solver, force, C_T, stationarity, grid-convergence, or experimental-accuracy claim is made.",
        ],
        "reproduction_differences": reproduction_differences,
        "max_x91_relative_difference": max_reproduction_difference,
        "phase_grids": grids,
        "summaries": summaries,
        "counterexample_lengths": counterexample_lengths,
        "magnitude_lengths": magnitude_lengths,
        "robust_phase": robust,
        "gates": gates,
        "acceptance_gates": acceptance_gates,
        "acceptance_supported": acceptance_supported,
        "hypothesis_supported": hypothesis_supported,
        "disposition": disposition,
    }


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    lines = [
        "# X94 - robust multi-objective SUBOFF axis-phase audit",
        "",
        "## Scope and independence",
        "",
        "- Independently reimplemented the phase geometry measurement and reproduced all 128 X91 grid rows at L=40/120 across four metrics.",
        "- Enumerated the full 8 x 8 y/z phase grid at L=40/60/120/180/240 (320 phase points).",
        "- Objective: minimize the worst absolute relative error across volume ratio, midbody radius ratio, and projected-area ratio.",
        "- Shared with X01/X91: production mask, analytic profile derivative, and archived analytic area/volume references.",
        "- No solver step, force history, C_T, stationarity result, or remote job is used.",
        "",
        "## Predeclared gates",
        "",
        "| gate | result | key number |",
        "|---|---|---:|",
        f"| X91 reproduction <= {REPRO_TOL:g} | {audit['gates']['x91_reproduction']} | {audit['max_x91_relative_difference']:.3e} |",
        f"| 320 phase points | {audit['gates']['grid_completeness']} | 5 x 64 |",
        f"| >= {COUNTEREXAMPLE_MIN_LENGTHS} counterexample lengths | {audit['gates']['counterexample_length_count']} | {len(audit['counterexample_lengths'])} |",
        f"| >= {IMPROVEMENT_MIN_LENGTHS} improvements >= {IMPROVEMENT_MIN:g} | {audit['gates']['magnitude_length_count']} | {len(audit['magnitude_lengths'])} |",
        f"| no joint pass at L=40/60 | {audit['gates']['no_joint_pass_L40_L60']} | {sum(next(s for s in audit['summaries'] if s['length_lu'] == L)['joint_pass_count'] for L in (40.0, 60.0))} |",
        f"| all metrics finite | {audit['gates']['all_finite']} | true |",
        "",
        f"Acceptance gates passed: **{audit['acceptance_supported']}**. Full preregistered hypothesis supported: **{audit['hypothesis_supported']}**.",
        ("The failed `no_joint_pass_L40_L60` prediction is retained as a falsified sub-hypothesis; it is not rewritten." if not audit["gates"]["no_joint_pass_L40_L60"] else "The `no_joint_pass_L40_L60` prediction passed."),
        "",
        "## Length-specific minimax result",
        "",
        "Errors are absolute relative errors; improvement is reported in percentage points (pp).",
        "",
        "| L | baseline worst | baseline dominant | best phase | best worst | improvement (pp) | joint passes | Pareto size |",
        "|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in audit["summaries"]:
        lines.append(
            f"| {int(row['length_lu'])} | {row['baseline_worst_error']:.8g} | {row['baseline_dominant_metric']} | "
            f"({row['best_phase'][0]:g}, {row['best_phase'][1]:g}) | {row['best_worst_error']:.8g} | "
            f"{row['improvement_percentage_points']:.6g} | {row['joint_pass_count']} | {row['pareto_count']} |"
        )
    robust = audit["robust_phase"]
    lines.extend(
        [
            "",
            "## Cross-length robust phase",
            "",
            f"- Best by absolute worst error: `{robust['best_by_absolute_worst_error']['phase']}`, worst error `{robust['best_by_absolute_worst_error']['worst_error_across_lengths']:.8g}`.",
            f"- Best by maximum regret: `{robust['best_by_max_regret']['phase']}`, maximum regret `{robust['best_by_max_regret']['max_regret']:.8g}`.",
            f"- Quarter-cell ranks `{robust['baseline_rank_absolute_worst_error']}/64` by absolute worst error and `{robust['baseline_rank_max_regret']}/64` by maximum regret.",
            "",
            "## Disposition",
            "",
            f"**{audit['disposition']}.**",
            "",
            "The result is a geometry-only decision aid. It does not establish a hydrodynamic drag error or a continuous global optimum.",
            "",
            "## Interpretation limits",
            "",
            "- The 8 x 8 grid is finite; the best sampled phase is not proven to be the continuous global optimum.",
            "- Geometry ratios are deterministic voxel accounting, not hydrodynamic errors.",
            "- Projected area is the normal-corrected estimator; staircase face-count area is reproduced but not optimized because it has a known nonzero asymptotic bias.",
            "- No pressure/friction decomposition is used.",
            "- Status: pending independent review.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x94_phase_minimax.py --out docs/suboff_accuracy/X94_phase_minimax.json --md docs/suboff_accuracy/X94_phase_minimax.md",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x94_phase_minimax.py --check",
            "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x94_test_phase_minimax.py",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/suboff_accuracy/X94_phase_minimax.json"))
    parser.add_argument("--md", type=Path, default=Path("docs/suboff_accuracy/X94_phase_minimax.md"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit = run_audit()
    if args.check:
        result = compare_evidence(audit, args.out)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0 if result["passed"] else 1
    audit["generated_at"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(audit, args.md)
    print(
        json.dumps(
            {
                "max_x91_relative_difference": audit["max_x91_relative_difference"],
                "counterexample_lengths": audit["counterexample_lengths"],
                "magnitude_lengths": audit["magnitude_lengths"],
                "gates": audit["gates"],
                "acceptance_gates": audit["acceptance_gates"],
                "acceptance_supported": audit["acceptance_supported"],
                "hypothesis_supported": audit["hypothesis_supported"],
                "disposition": audit["disposition"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if audit["acceptance_supported"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
