#!/usr/bin/env python3
"""X298 - resolution audit of the X04 longitudinal lattice-phase claim.

X04 reported a *material* longitudinal lattice-phase sensitivity of the
production bare-hull voxel mask, but it only sampled L=40 (full 8x8x8 grid)
and L=60 (x-only sweep).  The confirmation run for the main anchor is planned
at a much finer resolution, so the audit asks whether that magnitude
generalises.

This module re-implements the three X01 voxel geometry metrics for one
three-axis lattice phase with an independent exposed-face walk (chunked
three-dimensional boolean differences over the whole mask).  It does not call
the X04 or X121 metric functions.  Shared inputs are the production mask
builder and the X01 analytic profile plus the archived analytic volume and
area references.

Outputs (deterministic, no solver step, no force, no C_T):

* reproduction of the 16 x-only rows committed by X04 (L=40 and L=60);
* an 8-point x-phase sweep (y=z=0) at L in {40, 60, 120, 180, 240};
* per-length spreads and baseline-to-best improvements for the three metrics;
* the pre-registered verdicts M1-M4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tensorlbm.suboff_cad import SuboffConfig, SuboffHullType, build_suboff_mask
from tools.suboff_accuracy.x01_geometry_fidelity import _SUBOFF_L_FT, profile_ft

X04_JSON = Path("docs/suboff_accuracy/X04_longitudinal_phase_audit.json")
X01_JSON = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
X94_JSON = Path("docs/suboff_accuracy/X94_phase_minimax.json")
PHASES = tuple(index / 8.0 for index in range(8))
LENGTHS = (40.0, 60.0, 120.0, 180.0, 240.0)
REPRO_LENGTHS = (40.0, 60.0)
BASELINE_PHASE = (0.0, 0.0, 0.0)
METRICS = ("volume_ratio", "area_proj_ratio", "area_face_ratio")
ROW_FIELDS = (
    "cells",
    "volume_ratio",
    "area_proj_ratio",
    "area_face_ratio",
    "faces_lateral",
    "faces_axial",
    "first_solid_x",
    "last_solid_x",
    "bow_tip_x",
    "stern_tip_x",
)
REPRO_TOL = 1.0e-12
MATERIAL_SPREAD = 0.005
DECAY_FACTOR = 0.5
MATERIAL_IMPROVEMENT = 0.005
CHUNK = 16
FINE_PHASES = tuple(index / 32.0 for index in range(32))
FINE_LENGTHS = (120.0, 240.0)
ROBUST_TRANSVERSE = (0.125, 0.625)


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


def _relative_difference(measured: float, archived: float) -> float:
    if measured == archived:
        return 0.0
    scale = max(abs(measured), abs(archived))
    if scale == 0.0:
        return 0.0
    return abs(measured - archived) / scale


def _azimuth_factor(l1: np.ndarray, rad: np.ndarray) -> np.ndarray:
    """(|dy|+|dz|)/rho with the on-axis limit replaced by 4/pi (X01 definition)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(rad > 1.0e-12, l1 / np.maximum(rad, 1.0e-30), 4.0 / math.pi)


def _weight_block(slope: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """1/||n||_1 weights for a block of x columns; infinite slope gives 1.

    ``azimuth`` has shape (nz, ny[, ny-1]) and ``slope`` is broadcast over the
    trailing x axis of the block.
    """
    s = np.asarray(slope, dtype=np.float64)[None, None, :]
    finite = np.isfinite(s)
    safe = np.where(finite, s, 0.0)
    weights = np.sqrt(1.0 + safe * safe) / (np.abs(safe) + azimuth[:, :, None])
    return np.where(finite, weights, 1.0)


def _mask(
    length: float,
    *,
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
    return np.asarray(mask.numpy(), dtype=bool)


def independent_metrics(
    length: float,
    offset_x: float,
    offset_y: float,
    offset_z: float,
    *,
    analytic_volume: float,
    analytic_area: float,
    chunk: int = CHUNK,
) -> dict[str, Any]:
    """Voxel geometry metrics for one lattice phase (independent face walk)."""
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
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError("chunk must be a positive integer")

    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    if nx < 4 or ny < 4 or nz < 4:
        raise ValueError("length is too small for the audit grid")
    cx = 0.35 * nx + offset_x
    cy = ny / 2.0 + offset_y
    cz = nz / 2.0 + offset_z
    config = SuboffConfig()

    solid = _mask(length, nx=nx, ny=ny, nz=nz, cx=cx, cy=cy, cz=cz)
    if solid.shape != (nz, ny, nx):
        raise ValueError("mask shape does not match the audit grid")
    counts_x = solid.reshape(-1, nx).sum(axis=0)
    solid_cols = np.nonzero(counts_x)[0]
    if solid_cols.size == 0:
        raise ValueError("empty hull mask")
    cells = int(counts_x.sum())

    x_bow = cx - length / 2.0
    x_lu = np.arange(nx, dtype=np.float64)
    _, slope_col_ft = profile_ft((x_lu - x_bow) / length * _SUBOFF_L_FT)
    slope_col = slope_col_ft * config.r_over_l * _SUBOFF_L_FT
    _, slope_half_ft = profile_ft((x_lu + 0.5 - x_bow) / length * _SUBOFF_L_FT)
    slope_half = slope_half_ft * config.r_over_l * _SUBOFF_L_FT

    dy = np.arange(ny, dtype=np.float64) - cy
    dz = np.arange(nz, dtype=np.float64) - cz
    dy_f = dy + 0.5
    dz_f = dz + 0.5
    az_cell = _azimuth_factor(
        np.abs(dy)[None, :] + np.abs(dz)[:, None],
        np.sqrt(dy[None, :] ** 2 + dz[:, None] ** 2),
    )
    az_yf = _azimuth_factor(
        (np.abs(dy_f)[None, :] + np.abs(dz)[:, None])[:, :-1],
        np.sqrt(dy_f[None, :] ** 2 + dz[:, None] ** 2)[:, :-1],
    )
    az_zf = _azimuth_factor(
        (np.abs(dy)[None, :] + np.abs(dz_f)[:, None])[:-1, :],
        np.sqrt(dy[None, :] ** 2 + dz_f[:, None] ** 2)[:-1, :],
    )

    # The production mask is indexed [z, y, x].
    exposed_y = solid[:, :-1, :] != solid[:, 1:, :]
    exposed_z = solid[:-1, :, :] != solid[1:, :, :]
    exposed_x = solid[:, :, :-1] != solid[:, :, 1:]
    n_lateral = int(exposed_y.sum()) + int(exposed_z.sum())
    n_axial = int(exposed_x.sum())
    n_faces = n_lateral + n_axial
    if n_faces <= 0:
        raise ValueError("hull mask has no exposed faces")

    projected = 0.0
    for x0 in range(0, nx, chunk):
        x1 = min(nx, x0 + chunk)
        block_y = _weight_block(slope_col[x0:x1], az_yf)
        projected += float((block_y * exposed_y[:, :, x0:x1]).sum())
        block_z = _weight_block(slope_col[x0:x1], az_zf)
        projected += float((block_z * exposed_z[:, :, x0:x1]).sum())
        xa1 = min(x1, nx - 1)
        if xa1 > x0:
            block_x = _weight_block(slope_half[x0:xa1], az_cell)
            projected += float((block_x * exposed_x[:, :, x0:xa1]).sum())

    return {
        "length_lu": float(length),
        "offset_x": float(offset_x),
        "offset_y": float(offset_y),
        "offset_z": float(offset_z),
        "cells": cells,
        "volume_ratio": float(cells / analytic_volume),
        "area_proj_ratio": float(projected / analytic_area),
        "area_face_ratio": float(n_faces / analytic_area),
        "faces_lateral": n_lateral,
        "faces_axial": n_axial,
        "first_solid_x": int(solid_cols[0]),
        "last_solid_x": int(solid_cols[-1]),
        "bow_tip_x": float(x_bow),
        "stern_tip_x": float(x_bow + length),
    }


def _references() -> dict[float, dict[str, float]]:
    archive = json.loads(X01_JSON.read_text(encoding="utf-8"))
    return {
        float(row["length_lu"]): {
            "volume": float(row["volume_analytic_lu3"]),
            "area": float(row["area_analytic_lu2"]),
        }
        for row in archive["voxel_ladder"]
    }


def _x01_ladder_rows() -> dict[float, dict[str, Any]]:
    archive = json.loads(X01_JSON.read_text(encoding="utf-8"))
    return {float(row["length_lu"]): row for row in archive["voxel_ladder"]}


def _x94_l240_grid() -> list[dict[str, Any]]:
    archive = json.loads(X94_JSON.read_text(encoding="utf-8"))
    grid = archive["phase_grids"]["L240"]
    if not isinstance(grid, list) or not grid:
        raise ValueError("the X94 L=240 phase grid is missing")
    return list(grid)


def _x04_x_only_rows() -> dict[float, list[dict[str, Any]]]:
    archive = json.loads(X04_JSON.read_text(encoding="utf-8"))
    rows_40 = [
        row
        for row in archive["full_grid_L40"]
        if float(row["offset_y"]) == 0.0 and float(row["offset_z"]) == 0.0
    ]
    rows_60 = list(archive["x_sweep_L60"])
    return {40.0: rows_40, 60.0: rows_60}


def _summary(rows: Sequence[dict[str, Any]], metric: str, length: float) -> dict[str, Any]:
    base = [
        row
        for row in rows
        if (row["offset_x"], row["offset_y"], row["offset_z"]) == BASELINE_PHASE
    ]
    if len(base) != 1:
        raise ValueError("exactly one baseline row is required")
    baseline = base[0]
    best = min(rows, key=lambda row: (abs(row[metric] - 1.0), row["offset_x"]))
    values = [float(row[metric]) for row in rows]
    baseline_error = abs(float(baseline[metric]) - 1.0)
    best_error = abs(float(best[metric]) - 1.0)
    spread = max(values) - min(values)
    return {
        "length_lu": float(length),
        "metric": metric,
        "baseline_phase": list(BASELINE_PHASE),
        "baseline_value": float(baseline[metric]),
        "baseline_abs_error": float(baseline_error),
        "best_phase": [float(best["offset_x"]), float(best["offset_y"]), float(best["offset_z"])],
        "best_value": float(best[metric]),
        "best_abs_error": float(best_error),
        "improvement": float(baseline_error - best_error),
        "min": float(min(values)),
        "max": float(max(values)),
        "spread": float(spread),
        "counterexample": bool(baseline_error - best_error > 0.0),
        "material_spread": bool(spread >= MATERIAL_SPREAD),
    }


def _slim_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "offset_x": float(row["offset_x"]),
            "offset_y": float(row["offset_y"]),
            "offset_z": float(row["offset_z"]),
            **{metric: float(row[metric]) for metric in METRICS},
        }
        for row in rows
    ]


def _spreads(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    return {
        metric: float(
            max(float(row[metric]) for row in rows) - min(float(row[metric]) for row in rows)
        )
        for metric in METRICS
    }


def _abs_errors(
    rows: Sequence[dict[str, Any]],
    baseline_phase: tuple[float, float, float] = BASELINE_PHASE,
) -> dict[str, dict[str, float]]:
    base = [
        row
        for row in rows
        if (row["offset_x"], row["offset_y"], row["offset_z"]) == baseline_phase
    ]
    if len(base) != 1:
        raise ValueError("exactly one baseline row is required")
    return {
        metric: {
            "baseline": float(abs(float(base[0][metric]) - 1.0)),
            "best": float(min(abs(float(row[metric]) - 1.0) for row in rows)),
        }
        for metric in METRICS
    }


def _decay_exponent(lengths: Sequence[float], spreads: Sequence[float]) -> float:
    """Least-squares slope of log(spread) against log(length); positive = decay."""
    xs = np.log(np.asarray(lengths, dtype=np.float64))
    ys = np.log(np.asarray(spreads, dtype=np.float64))
    if np.any(ys <= -700.0):
        raise ValueError("spread is not positive; the power-law fit is undefined")
    x_mean = xs.mean()
    y_mean = ys.mean()
    denom = float(((xs - x_mean) ** 2).sum())
    if denom <= 0.0:
        raise ValueError("at least two distinct lengths are required")
    slope = float(((xs - x_mean) * (ys - y_mean)).sum() / denom)
    return -slope


def _verdicts(
    summaries: Sequence[dict[str, Any]],
    exponents: dict[str, float],
    max_repro_difference: float,
    max_ladder_difference: float = 0.0,
    max_extreme_difference: float = 0.0,
) -> dict[str, Any]:
    by_length = {(s["length_lu"], s["metric"]): s for s in summaries}

    def spread(length: float, metric: str) -> float:
        return float(by_length[(length, metric)]["spread"])

    def improvement(length: float, metric: str) -> float:
        return float(by_length[(length, metric)]["improvement"])

    m1 = (
        spread(240.0, "volume_ratio") <= MATERIAL_SPREAD
        and spread(240.0, "area_proj_ratio") <= MATERIAL_SPREAD
    )
    m2 = (
        spread(240.0, "volume_ratio") <= DECAY_FACTOR * spread(60.0, "volume_ratio")
        and spread(240.0, "area_proj_ratio") <= DECAY_FACTOR * spread(60.0, "area_proj_ratio")
    )
    m3 = (
        improvement(240.0, "volume_ratio") <= MATERIAL_IMPROVEMENT
        and improvement(240.0, "area_proj_ratio") <= MATERIAL_IMPROVEMENT
    )
    m4 = {metric: bool(exponents[metric] >= 1.0) for metric in METRICS}
    reproduction = bool(max_repro_difference <= REPRO_TOL)
    ladder_reproduction = bool(max_ladder_difference <= REPRO_TOL)
    extreme_reproduction = bool(max_extreme_difference <= REPRO_TOL)
    if not (reproduction and ladder_reproduction and extreme_reproduction):
        disposition = (
            "inconclusive: the independent implementation does not match the committed X04 rows"
        )
    elif m1 and m2 and m3:
        disposition = (
            "supported: the X04 material magnitude does not generalise to the L=240 grid"
        )
    else:
        disposition = (
            "falsified: the X04 material magnitude persists at L=240; the phase must be "
            "pinned for the confirmation run"
        )
    return {
        "reproduction": reproduction,
        "max_reproduction_relative_difference": float(max_repro_difference),
        "x01_ladder_reproduction": ladder_reproduction,
        "max_x01_ladder_relative_difference": float(max_ladder_difference),
        "x94_extreme_reproduction": extreme_reproduction,
        "max_x94_extreme_relative_difference": float(max_extreme_difference),
        "M1_spread_L240_below_material": bool(m1),
        "M2_spread_decays_from_L60": bool(m2),
        "M3_improvement_L240_below_material": bool(m3),
        "M4_decay_exponent_at_least_one": m4,
        "decay_exponents": {metric: float(exponents[metric]) for metric in METRICS},
        "disposition": disposition,
    }


def run_audit(timings: dict[str, float] | None = None) -> dict[str, Any]:
    references = _references()
    x04_rows = _x04_x_only_rows()
    elapsed: dict[str, float] = {} if timings is None else timings
    rows: list[dict[str, Any]] = []
    # ``elapsed`` is reported by main() and deliberately kept out of the artifact:
    # the artifact must be bit-reproducible across runs and platforms.
    for length in LENGTHS:
        reference = references[length]
        started = time.perf_counter()
        for offset_x in PHASES:
            rows.append(
                independent_metrics(
                    length,
                    offset_x,
                    0.0,
                    0.0,
                    analytic_volume=reference["volume"],
                    analytic_area=reference["area"],
                )
            )
        elapsed[f"{length:.0f}"] = float(time.perf_counter() - started)

    differences: list[dict[str, Any]] = []
    for length in REPRO_LENGTHS:
        archived = {float(row["offset_x"]): row for row in x04_rows[length]}
        for row in rows:
            if float(row["length_lu"]) != length:
                continue
            target = archived[float(row["offset_x"])]
            for field in ROW_FIELDS:
                differences.append(
                    {
                        "length_lu": float(length),
                        "offset_x": float(row["offset_x"]),
                        "field": field,
                        "archived": float(target[field]),
                        "measured": float(row[field]),
                        "relative_difference": _relative_difference(
                            float(row[field]), float(target[field])
                        ),
                    }
                )
    max_repro = max(item["relative_difference"] for item in differences)

    # Independent replay of the X01 committed ladder at the baseline phase.
    ladder_rows = _x01_ladder_rows()
    ladder_differences: list[dict[str, Any]] = []
    measured_by_length = {
        float(row["length_lu"]): row
        for row in rows
        if (row["offset_x"], row["offset_y"], row["offset_z"]) == BASELINE_PHASE
    }
    for length in sorted(ladder_rows):
        if length in measured_by_length:
            measured = measured_by_length[length]
        else:
            measured = independent_metrics(
                length,
                0.0,
                0.0,
                0.0,
                analytic_volume=references[length]["volume"],
                analytic_area=references[length]["area"],
            )
        for field in ROW_FIELDS:
            ladder_differences.append(
                {
                    "length_lu": float(length),
                    "field": field,
                    "archived": float(ladder_rows[length][field]),
                    "measured": float(measured[field]),
                    "relative_difference": _relative_difference(
                        float(measured[field]), float(ladder_rows[length][field])
                    ),
                }
            )
    max_ladder = max(item["relative_difference"] for item in ladder_differences)

    # Exploratory cross-reference (added after the sweep): the two extreme rows
    # of the committed X94 L=240 transverse (y/z) grid are replayed here.
    grid = _x94_l240_grid()
    area_values = [float(row["area_proj_ratio"]) for row in grid]
    volume_values = [float(row["volume_ratio"]) for row in grid]
    extremes: list[dict[str, Any]] = []
    for label, index in (
        ("area_proj_min", int(np.argmin(area_values))),
        ("area_proj_max", int(np.argmax(area_values))),
    ):
        target = grid[index]
        measured = independent_metrics(
            240.0,
            0.0,
            float(target["offset_y"]),
            float(target["offset_z"]),
            analytic_volume=references[240.0]["volume"],
            analytic_area=references[240.0]["area"],
        )
        field_differences = {
            field: _relative_difference(float(measured[field]), float(target[field]))
            for field in (
                "cells",
                "volume_ratio",
                "area_proj_ratio",
                "area_face_ratio",
                "faces_lateral",
                "faces_axial",
            )
        }
        extremes.append(
            {
                "label": label,
                "offset_y": float(target["offset_y"]),
                "offset_z": float(target["offset_z"]),
                "archived_area_proj_ratio": float(target["area_proj_ratio"]),
                "measured_area_proj_ratio": float(measured["area_proj_ratio"]),
                "max_relative_difference": float(max(field_differences.values())),
            }
        )
    max_extreme = max(item["max_relative_difference"] for item in extremes)
    baseline_240 = measured_by_length[240.0]
    grid_baseline = [
        row
        for row in grid
        if float(row["offset_y"]) == 0.0 and float(row["offset_z"]) == 0.0
    ]
    if len(grid_baseline) != 1:
        raise ValueError("the X94 L=240 grid must contain exactly one baseline row")
    transverse = {
        "source": "X94 committed L=240 8x8 y/z grid; only the two extreme rows are replayed here",
        "rows": len(grid),
        "area_proj_ratio_min": float(min(area_values)),
        "area_proj_ratio_max": float(max(area_values)),
        "area_proj_spread": float(max(area_values) - min(area_values)),
        "volume_ratio_min": float(min(volume_values)),
        "volume_ratio_max": float(max(volume_values)),
        "volume_spread": float(max(volume_values) - min(volume_values)),
        "archived_baseline_area_proj_ratio": float(grid_baseline[0]["area_proj_ratio"]),
        "measured_baseline_area_proj_ratio": float(baseline_240["area_proj_ratio"]),
        "baseline_is_area_maximum": bool(
            float(grid_baseline[0]["area_proj_ratio"]) == max(area_values)
        ),
        "verified_extremes": extremes,
        "max_verified_relative_difference": float(max_extreme),
    }

    summaries = [
        _summary([row for row in rows if float(row["length_lu"]) == length], metric, length)
        for length in LENGTHS
        for metric in METRICS
    ]
    exponents = {
        metric: _decay_exponent(
            list(LENGTHS),
            [
                float(
                    next(
                        s["spread"]
                        for s in summaries
                        if s["length_lu"] == length and s["metric"] == metric
                    )
                )
                for length in LENGTHS
            ],
        )
        for metric in METRICS
    }
    # Exploratory robustness (added after the pre-registered sweep): a finer
    # x-phase sampling and the longitudinal lever at the X121 robust transverse
    # phase.  These do not enter the pre-registered verdicts.
    fine: dict[str, Any] = {}
    for length in FINE_LENGTHS:
        fine_rows = [
            independent_metrics(
                length,
                offset_x,
                0.0,
                0.0,
                analytic_volume=references[length]["volume"],
                analytic_area=references[length]["area"],
            )
            for offset_x in FINE_PHASES
        ]
        fine[f"{length:.0f}"] = {
            "rows": _slim_rows(fine_rows),
            "spreads": _spreads(fine_rows),
            "abs_errors": _abs_errors(fine_rows),
        }
    robust_rows = [
        independent_metrics(
            240.0,
            offset_x,
            ROBUST_TRANSVERSE[0],
            ROBUST_TRANSVERSE[1],
            analytic_volume=references[240.0]["volume"],
            analytic_area=references[240.0]["area"],
        )
        for offset_x in PHASES
    ]
    robustness = {
        "fine_x_sweep": fine,
        "robust_transverse_x_sweep_L240": {
            "offset_y": ROBUST_TRANSVERSE[0],
            "offset_z": ROBUST_TRANSVERSE[1],
            "rows": _slim_rows(robust_rows),
            "spreads": _spreads(robust_rows),
            "abs_errors": _abs_errors(
                robust_rows, (0.0, ROBUST_TRANSVERSE[0], ROBUST_TRANSVERSE[1])
            ),
        },
    }

    verdicts = _verdicts(summaries, exponents, max_repro, max_ladder, max_extreme)
    return {
        "lane": "X298",
        "kind": "audit",
        "target": "X04 longitudinal lattice-phase audit",
        "scope": "deterministic production-mask geometry audit; no solver steps, no force, no C_T",
        "source_hashes": {
            "x04_json": _sha256(X04_JSON),
            "x04_py": _sha256(Path("tools/suboff_accuracy/x04_longitudinal_phase_audit.py")),
            "x01_json": _sha256(X01_JSON),
            "x01_py": _sha256(Path("tools/suboff_accuracy/x01_geometry_fidelity.py")),
            "suboff_cad_py": _sha256(Path("src/tensorlbm/suboff_cad.py")),
        },
        "constants": {
            "phases": list(PHASES),
            "lengths": list(LENGTHS),
            "baseline_phase": list(BASELINE_PHASE),
            "metrics": list(METRICS),
            "repro_tolerance": REPRO_TOL,
            "material_spread": MATERIAL_SPREAD,
            "decay_factor": DECAY_FACTOR,
            "material_improvement": MATERIAL_IMPROVEMENT,
            "chunk": CHUNK,
        },
        "rows": rows,
        "reproduction_differences": differences,
        "max_reproduction_relative_difference": float(max_repro),
        "x01_ladder_differences": ladder_differences,
        "max_x01_ladder_relative_difference": float(max_ladder),
        "transverse_context_L240": transverse,
        "exploratory_robustness": robustness,
        "summaries": summaries,
        "verdicts": verdicts,
    }


def _compare(measured: Any, saved: Any, path: str, tol: float) -> list[str]:
    errors: list[str] = []
    if isinstance(saved, dict):
        if not isinstance(measured, dict):
            return [f"{path}: type mismatch"]
        for key in sorted(set(saved) | set(measured)):
            if key not in saved:
                errors.append(f"{path}.{key}: unexpected key")
            elif key not in measured:
                errors.append(f"{path}.{key}: missing key")
            else:
                errors.extend(_compare(measured[key], saved[key], f"{path}.{key}", tol))
        return errors
    if isinstance(saved, list):
        if not isinstance(measured, list) or len(measured) != len(saved):
            return [f"{path}: list length or type mismatch"]
        for index, (m_item, s_item) in enumerate(zip(measured, saved)):
            errors.extend(_compare(m_item, s_item, f"{path}[{index}]", tol))
        return errors
    if isinstance(saved, bool) or saved is None or isinstance(saved, str):
        return [] if measured == saved else [f"{path}: {measured!r} != {saved!r}"]
    if isinstance(saved, (int, float)):
        if not isinstance(measured, (int, float)) or isinstance(measured, bool):
            return [f"{path}: type mismatch"]
        # Relative tolerance for the metrics; the absolute floor only absorbs
        # last-bit platform differences in the derived relative-difference
        # fields, which are themselves rounding residues of order 1e-15.
        scale = max(abs(float(measured)), abs(float(saved)))
        if abs(float(measured) - float(saved)) > max(tol * scale, tol):
            return [f"{path}: {measured!r} != {saved!r}"]
        return []
    return [f"{path}: unsupported type"]


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    lines: list[str] = []
    lines.append("# X298 - resolution audit of the X04 longitudinal lattice-phase claim")
    lines.append("")
    lines.append("## Scope and independence")
    lines.append("")
    lines.append(
        "- Independent exposed-face walk (chunked three-dimensional boolean differences); "
        "the X04 and X121 metric functions are not called."
    )
    lines.append(
        "- Shared inputs: production bare-hull mask builder and the X01 analytic profile "
        "plus archived analytic volume and area references."
    )
    lines.append(
        "- No solver step, force history, C_T or stationarity result; the enumeration is "
        "deterministic and is executed through the compute queue."
    )
    lines.append("")
    lines.append("## Reproduction of the committed X04 x-only rows")
    lines.append("")
    lines.append(
        f"- Rows compared: {len(audit['reproduction_differences'])} fields "
        f"(L=40 and L=60, 8 x-phases each, {len(ROW_FIELDS)} fields per row)."
    )
    lines.append(
        f"- Maximum relative difference: "
        f"{audit['max_reproduction_relative_difference']:.3e} (gate {REPRO_TOL:g})."
    )
    lines.append("")
    lines.append(
        f"- X01 ladder replay at the baseline phase: "
        f"{len({item['length_lu'] for item in audit['x01_ladder_differences']})} lengths, "
        f"maximum relative difference "
        f"{audit['max_x01_ladder_relative_difference']:.3e}."
    )
    lines.append("")
    lines.append("## x-phase sweep (y=z=0)")
    lines.append("")
    lines.append("| L | metric | baseline | baseline abs err | best phase x | best abs err | improvement | spread |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for s in audit["summaries"]:
        lines.append(
            f"| {s['length_lu']:.0f} | {s['metric']} | {s['baseline_value']:.6f} | "
            f"{s['baseline_abs_error']:.6f} | {s['best_phase'][0]:.3f} | "
            f"{s['best_abs_error']:.6f} | {s['improvement']:.6f} | {s['spread']:.6f} |"
        )
    lines.append("")
    lines.append("## Pre-registered verdicts")
    lines.append("")
    verdicts = audit["verdicts"]
    lines.append(f"- reproduction: {verdicts['reproduction']}")
    lines.append(f"- M1 (L=240 spread below {MATERIAL_SPREAD}): {verdicts['M1_spread_L240_below_material']}")
    lines.append(f"- M2 (L=240 spread <= {DECAY_FACTOR} x L=60 spread): {verdicts['M2_spread_decays_from_L60']}")
    lines.append(
        f"- M3 (L=240 baseline-to-best improvement below {MATERIAL_IMPROVEMENT}): "
        f"{verdicts['M3_improvement_L240_below_material']}"
    )
    for metric, ok in verdicts["M4_decay_exponent_at_least_one"].items():
        lines.append(
            f"- M4 {metric}: exponent {verdicts['decay_exponents'][metric]:.4f} "
            f"(>= 1: {ok})"
        )
    lines.append(f"- disposition: {verdicts['disposition']}")
    lines.append("")
    lines.append("## Exploratory cross-reference: transverse phase lever at L=240")
    lines.append("")
    lines.append(
        "Not pre-registered; added after the sweep to place the longitudinal result in "
        "context.  The committed X94 8x8 y/z grid at L=240 is cross-referenced and only "
        "its two extreme rows are replayed here."
    )
    lines.append("")
    transverse = audit["transverse_context_L240"]
    lines.append(
        f"- X94 rows: {transverse['rows']}; normal-corrected area ratio range "
        f"{transverse['area_proj_ratio_min']:.6f} .. {transverse['area_proj_ratio_max']:.6f} "
        f"(spread {transverse['area_proj_spread']:.6f})."
    )
    lines.append(
        f"- X94 volume ratio range {transverse['volume_ratio_min']:.6f} .. "
        f"{transverse['volume_ratio_max']:.6f} (spread {transverse['volume_spread']:.6f})."
    )
    lines.append(
        f"- Baseline phase (0,0,0) area ratio "
        f"{transverse['archived_baseline_area_proj_ratio']:.6f} (replayed here: "
        f"{transverse['measured_baseline_area_proj_ratio']:.6f}); the baseline row is the "
        f"grid maximum: {transverse['baseline_is_area_maximum']}."
    )
    lines.append(
        f"- Maximum relative difference of the two replayed extreme rows: "
        f"{transverse['max_verified_relative_difference']:.3e}."
    )
    lines.append("")
    lines.append("## Exploratory robustness (not pre-registered)")
    lines.append("")
    lines.append(
        "Added after the pre-registered sweep to test whether the L=240 bound is an "
        "artefact of the 8-point phase sampling or of the y=z=0 choice."
    )
    lines.append("")
    lines.append("| sweep | metric | spread | baseline abs err | best abs err |")
    lines.append("|---|---|---:|---:|---:|")
    robustness = audit["exploratory_robustness"]
    for length_key, block in sorted(robustness["fine_x_sweep"].items()):
        for metric in METRICS:
            lines.append(
                f"| 32-phase x sweep L={length_key} | {metric} | "
                f"{block['spreads'][metric]:.6f} | {block['abs_errors'][metric]['baseline']:.6f} | "
                f"{block['abs_errors'][metric]['best']:.6f} |"
            )
    block = robustness["robust_transverse_x_sweep_L240"]
    for metric in METRICS:
        lines.append(
            f"| 8-phase x sweep L=240 at y={block['offset_y']}, z={block['offset_z']} | "
            f"{metric} | {block['spreads'][metric]:.6f} | "
            f"{block['abs_errors'][metric]['baseline']:.6f} | "
            f"{block['abs_errors'][metric]['best']:.6f} |"
        )
    lines.append("")
    lines.append("## Interpretation limits")
    lines.append("")
    lines.append(
        "- Geometry diagnostics bound the geometric lever only; they do not establish a C_T "
        "change, which would need a solver experiment at matched stationarity."
    )
    lines.append(
        "- The sweep holds y=z=0; the transverse phases at L>=120 are covered by X94 and are "
        "not re-audited here."
    )
    lines.append("- Status: pending independent review.")
    lines.append("")
    lines.append("## Reproduction commands")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "PYTHONPATH=src:. python3 tools/suboff_accuracy/x298_phase_resolution_audit.py "
        "--out docs/suboff_accuracy/X298_phase_resolution_audit.json "
        "--md docs/suboff_accuracy/X298_phase_resolution_audit.md"
    )
    lines.append("PYTHONPATH=src:. python3 tools/suboff_accuracy/x298_phase_resolution_audit.py --check")
    lines.append("PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x298_test_phase_resolution_audit.py")
    lines.append("```")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    timings: dict[str, float] = {}
    audit = run_audit(timings)
    if args.check:
        saved = json.loads(Path("docs/suboff_accuracy/X298_phase_resolution_audit.json").read_text(encoding="utf-8"))
        errors = _compare(audit, saved, "audit", REPRO_TOL)
        if errors:
            for line in errors[:20]:
                print(f"evidence mismatch: {line}")
            print("evidence mismatch: rerun without --check to regenerate")
            return 1
        print("check PASS")
        return 0
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(audit, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(audit, args.md)
    verdicts = audit["verdicts"]
    print(
        f"max reproduction diff {audit['max_reproduction_relative_difference']:.3e}; "
        f"disposition: {verdicts['disposition']}"
    )
    print(
        "elapsed per length (not stored): "
        + ", ".join(f"L={key}: {value:.2f}s" for key, value in timings.items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
