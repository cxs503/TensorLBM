#!/usr/bin/env python3
"""Independent longitudinal-phase audit for the production SUBOFF hull mask.

The audit replays selected X01 baseline rows, enumerates the full 8 x 8 x 8
lattice-phase grid at L=40, and performs an x-only phase sweep at L=60.  It
uses the production mask builder but an independent exposed-face walk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tensorlbm.suboff_cad import SuboffConfig, SuboffHullType, build_suboff_mask
from tools.suboff_accuracy.x01_geometry_fidelity import (
    _SUBOFF_L_FT,
    analytic_quantities,
    profile_ft,
)

X01_JSON = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
PHASES = tuple(index / 8.0 for index in range(8))
REPLAY_LENGTHS = (40.0, 60.0, 90.0, 120.0, 180.0, 240.0)
FULL_GRID_LENGTH = 40.0
X_SWEEP_LENGTH = 60.0
BASELINE_PHASE = (0.0, 0.0, 0.0)
METRICS = ("volume_ratio", "area_proj_ratio", "area_face_ratio")
ARCHIVE_METRICS = (
    "cells",
    "volume_ratio",
    "area_proj_ratio",
    "area_face_ratio",
    "faces_lateral",
    "faces_axial",
)
REPRO_TOL = 1.0e-12
IMPROVEMENT_MIN = 0.001
COUNTEREXAMPLE_MIN_COUNT = 3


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


def _face_weight(slope: float, azimuth: np.ndarray) -> np.ndarray:
    """Reciprocal analytic-normal L1 weight, independently implemented."""
    if not math.isfinite(slope):
        return np.ones_like(azimuth)
    return math.sqrt(1.0 + slope * slope) / (abs(slope) + azimuth)


def _azimuth_factor(l1: np.ndarray, radius: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(radius > 1.0e-12, l1 / np.maximum(radius, 1.0e-30), 4.0 / math.pi)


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
    return mask.numpy()


def phase_metrics(
    length: float,
    offset_x: float,
    offset_y: float,
    offset_z: float,
    *,
    analytic_volume: float,
    analytic_area: float,
) -> dict[str, Any]:
    """Compute independent voxel geometry for one three-axis lattice phase."""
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

    solid = _mask(length, nx=nx, ny=ny, nz=nz, cx=cx, cy=cy, cz=cz)
    counts = solid.sum(axis=(0, 1)).astype(np.int64)
    solid_cols = np.nonzero(counts)[0]
    if solid_cols.size == 0:
        raise ValueError("empty hull mask")

    x_bow = cx - length / 2.0
    x_lu = np.arange(nx, dtype=np.float64)
    xi = (x_lu - x_bow) / length
    rho_col, slope_col_ft = profile_ft(xi * _SUBOFF_L_FT)
    r_col = rho_col * radius
    slope_col = slope_col_ft * config.r_over_l * _SUBOFF_L_FT
    xi_half = (x_lu + 0.5 - x_bow) / length
    _, slope_half_ft = profile_ft(xi_half * _SUBOFF_L_FT)
    slope_half = slope_half_ft * config.r_over_l * _SUBOFF_L_FT

    dy = np.arange(ny, dtype=np.float64) - cy
    dz = np.arange(nz, dtype=np.float64) - cz
    rad_cell = np.sqrt(dy[None, :] ** 2 + dz[:, None] ** 2)
    l1_cell = np.abs(dy)[None, :] + np.abs(dz)[:, None]
    dy_f = dy + 0.5
    dz_f = dz + 0.5
    rad_yf = np.sqrt(dy_f[None, :] ** 2 + dz[:, None] ** 2)[:, :-1]
    l1_yf = (np.abs(dy_f)[None, :] + np.abs(dz)[:, None])[:, :-1]
    rad_zf = np.sqrt(dy[None, :] ** 2 + dz_f[:, None] ** 2)[:-1, :]
    l1_zf = (np.abs(dy)[None, :] + np.abs(dz_f)[:, None])[:-1, :]
    az_cell = _azimuth_factor(l1_cell, rad_cell)
    az_yf = _azimuth_factor(l1_yf, rad_yf)
    az_zf = _azimuth_factor(l1_zf, rad_zf)

    n_lateral = 0
    n_axial = 0
    projected_area = 0.0
    x_lo = max(0, int(solid_cols[0]) - 1)
    x_hi = min(nx - 1, int(solid_cols[-1]) + 1)
    for x in range(x_lo, x_hi + 1):
        section = solid[:, :, x]
        for left, right, azimuth in (
            (section[:, :-1], section[:, 1:], az_yf),
            (section[:-1, :], section[1:, :], az_zf),
        ):
            exposed = left != right
            count = int(exposed.sum())
            if count:
                n_lateral += count
                projected_area += float(_face_weight(float(slope_col[x]), azimuth[exposed]).sum())
        if x + 1 <= nx - 1:
            exposed = section != solid[:, :, x + 1]
            count = int(exposed.sum())
            if count:
                n_axial += count
                projected_area += float(
                    _face_weight(float(slope_half[x]), az_cell[exposed]).sum()
                )

    cells = int(counts.sum())
    n_faces = n_lateral + n_axial
    if n_faces <= 0:
        raise ValueError("hull mask has no exposed faces")
    return {
        "length_lu": float(length),
        "offset_x": float(offset_x),
        "offset_y": float(offset_y),
        "offset_z": float(offset_z),
        "cells": cells,
        "volume_ratio": float(cells / analytic_volume),
        "area_proj_ratio": float(projected_area / analytic_area),
        "area_face_ratio": float(n_faces / analytic_area),
        "faces_lateral": n_lateral,
        "faces_axial": n_axial,
        "first_solid_x": int(solid_cols[0]),
        "last_solid_x": int(solid_cols[-1]),
        "bow_tip_x": float(x_bow),
        "stern_tip_x": float(x_bow + length),
    }


def _relative_difference(measured: float, archived: float) -> float:
    if archived == 0.0:
        return abs(measured - archived)
    return abs(measured / archived - 1.0)


def _best_rows(
    rows: Sequence[dict[str, Any]],
    metric: str,
    baseline_phase: tuple[float, float, float],
) -> dict[str, Any]:
    baseline = next(
        row
        for row in rows
        if (row["offset_x"], row["offset_y"], row["offset_z"]) == baseline_phase
    )
    best = min(
        rows,
        key=lambda row: (
            abs(row[metric] - 1.0),
            row["offset_x"],
            row["offset_y"],
            row["offset_z"],
        ),
    )
    baseline_error = abs(baseline[metric] - 1.0)
    best_error = abs(best[metric] - 1.0)
    improvement = baseline_error - best_error
    return {
        "metric": metric,
        "baseline_phase": list(baseline_phase),
        "baseline_value": baseline[metric],
        "baseline_abs_error": baseline_error,
        "best_phase": [best["offset_x"], best["offset_y"], best["offset_z"]],
        "best_value": best[metric],
        "best_abs_error": best_error,
        "improvement": improvement,
        "counterexample": bool(improvement > REPRO_TOL),
        "magnitude_gate": bool(improvement >= IMPROVEMENT_MIN),
    }


def _spread(rows: Sequence[dict[str, Any]], metric: str) -> dict[str, Any]:
    values = [float(row[metric]) for row in rows]
    return {"metric": metric, "min": min(values), "max": max(values), "spread": max(values) - min(values)}


def run_audit() -> dict[str, Any]:
    archive_path = X01_JSON
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    archive_ladder = {float(row["length_lu"]): row for row in archive["voxel_ladder"]}

    replay: list[dict[str, Any]] = []
    replay_differences: list[dict[str, Any]] = []
    for length in REPLAY_LENGTHS:
        reference = archive_ladder[length]
        measured = phase_metrics(
            length,
            0.0,
            0.0,
            0.0,
            analytic_volume=float(reference["volume_analytic_lu3"]),
            analytic_area=float(reference["area_analytic_lu2"]),
        )
        replay.append(measured)
        for metric in ARCHIVE_METRICS:
            archived_value = float(reference[metric])
            replay_differences.append(
                {
                    "length_lu": length,
                    "metric": metric,
                    "archived": archived_value,
                    "measured": float(measured[metric]),
                    "relative_difference": _relative_difference(
                        float(measured[metric]), archived_value
                    ),
                }
            )

    full_reference = archive_ladder[FULL_GRID_LENGTH]
    full_rows = [
        phase_metrics(
            FULL_GRID_LENGTH,
            offset_x,
            offset_y,
            offset_z,
            analytic_volume=float(full_reference["volume_analytic_lu3"]),
            analytic_area=float(full_reference["area_analytic_lu2"]),
        )
        for offset_x in PHASES
        for offset_y in PHASES
        for offset_z in PHASES
    ]
    full_summaries = [
        {"length_lu": FULL_GRID_LENGTH, **_best_rows(full_rows, metric, BASELINE_PHASE)}
        for metric in METRICS
    ]
    full_spreads = [_spread(full_rows, metric) for metric in METRICS]
    full_x_only = [row for row in full_rows if row["offset_y"] == 0.0 and row["offset_z"] == 0.0]
    full_x_summaries = [
        {"length_lu": FULL_GRID_LENGTH, **_best_rows(full_x_only, metric, BASELINE_PHASE)}
        for metric in METRICS
    ]

    sweep_reference = archive_ladder[X_SWEEP_LENGTH]
    sweep_rows = [
        phase_metrics(
            X_SWEEP_LENGTH,
            offset_x,
            0.0,
            0.0,
            analytic_volume=float(sweep_reference["volume_analytic_lu3"]),
            analytic_area=float(sweep_reference["area_analytic_lu2"]),
        )
        for offset_x in PHASES
    ]
    sweep_summaries = [
        {"length_lu": X_SWEEP_LENGTH, **_best_rows(sweep_rows, metric, BASELINE_PHASE)}
        for metric in METRICS
    ]
    sweep_spreads = [_spread(sweep_rows, metric) for metric in METRICS]

    max_replay_difference = max(row["relative_difference"] for row in replay_differences)
    counterexamples = [
        row
        for row in full_summaries + full_x_summaries + sweep_summaries
        if row["counterexample"] and row["magnitude_gate"]
    ]
    all_rows = replay + full_rows + sweep_rows
    finite_metrics = all(
        math.isfinite(float(row[metric]))
        for row in all_rows
        for metric in METRICS + ("cells", "faces_lateral", "faces_axial")
    )
    gates = {
        "archive_reproduction": bool(max_replay_difference <= REPRO_TOL),
        "full_grid_completeness": bool(len(full_rows) == len(PHASES) ** 3),
        "x_sweep_completeness": bool(len(sweep_rows) == len(PHASES)),
        "counterexample_count": bool(len(counterexamples) >= COUNTEREXAMPLE_MIN_COUNT),
        "finite_metrics": bool(finite_metrics),
    }
    return {
        "lane": "X04",
        "scope": "deterministic production-mask geometry audit; no solver steps",
        "source_hashes": {
            "x01_geometry_fidelity_json": _sha256(archive_path),
            "x01_geometry_fidelity_py": _sha256(Path("tools/suboff_accuracy/x01_geometry_fidelity.py")),
            "suboff_cad_py": _sha256(Path("src/tensorlbm/suboff_cad.py")),
        },
        "constants": {
            "phases": list(PHASES),
            "replay_lengths": list(REPLAY_LENGTHS),
            "full_grid_length": FULL_GRID_LENGTH,
            "x_sweep_length": X_SWEEP_LENGTH,
            "baseline_phase": list(BASELINE_PHASE),
            "metrics": list(METRICS),
            "repro_tolerance": REPRO_TOL,
            "improvement_min": IMPROVEMENT_MIN,
            "counterexample_min_count": COUNTEREXAMPLE_MIN_COUNT,
        },
        "replay": replay,
        "replay_differences": replay_differences,
        "max_replay_relative_difference": max_replay_difference,
        "full_grid_L40": full_rows,
        "full_grid_L40_summaries": full_summaries,
        "full_grid_L40_spreads": full_spreads,
        "full_grid_L40_x_only_summaries": full_x_summaries,
        "x_sweep_L60": sweep_rows,
        "x_sweep_L60_summaries": sweep_summaries,
        "x_sweep_L60_spreads": sweep_spreads,
        "counterexamples": counterexamples,
        "gates": gates,
        "verdict": "PASS" if all(gates.values()) else "FAIL",
    }


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# X04 — longitudinal lattice-phase audit of the production SUBOFF mask",
        "",
        "## Scope and independence",
        "",
        "- Replayed six X01 baseline ladder rows with an independent exposed-face walk.",
        "- Enumerated all 512 phases on the 8 x 8 x 8 grid at L=40.",
        "- Enumerated an 8-point x-only sweep at L=60 with y=z=0.",
        "- Shared with X01: production mask builder, analytic profile, and analytic area/volume reference.",
        "- Independent here: three-axis phase enumeration, face walk, best-phase search, and claim disposition.",
        "- No solver step, force history, C_T, stationarity result, or remote job is part of this audit.",
        "",
        "## Reproduction gates",
        "",
        "| gate | result | key number |",
        "|---|---|---:|",
        f"| archive reproduction <= {REPRO_TOL:g} | {result['gates']['archive_reproduction']} | {result['max_replay_relative_difference']:.3e} |",
        f"| full grid rows = 512 | {result['gates']['full_grid_completeness']} | {len(result['full_grid_L40'])} |",
        f"| x-sweep rows = 8 | {result['gates']['x_sweep_completeness']} | {len(result['x_sweep_L60'])} |",
        f"| magnitude counterexamples >= {COUNTEREXAMPLE_MIN_COUNT} | {result['gates']['counterexample_count']} | {len(result['counterexamples'])} |",
        f"| all metrics finite | {result['gates']['finite_metrics']} | {result['gates']['finite_metrics']} |",
        "",
        "## Full 8 x 8 x 8 grid at L=40",
        "",
        "| metric | baseline (0,0,0) | baseline abs error | best phase | best value | best abs error | improvement | counterexample |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for row in result["full_grid_L40_summaries"]:
        lines.append(
            f"| {row['metric']} | {row['baseline_value']:.12g} | {row['baseline_abs_error']:.6g} | "
            f"({row['best_phase'][0]:.3f},{row['best_phase'][1]:.3f},{row['best_phase'][2]:.3f}) | "
            f"{row['best_value']:.12g} | {row['best_abs_error']:.6g} | {row['improvement']:.6g} | {row['counterexample']} |"
        )
    lines += [
        "",
        "## Longitudinal-only slice at L=40 (y=z=0)",
        "",
        "| metric | baseline abs error | best x phase | best abs error | improvement | counterexample |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in result["full_grid_L40_x_only_summaries"]:
        lines.append(
            f"| {row['metric']} | {row['baseline_abs_error']:.6g} | {row['best_phase'][0]:.3f} | "
            f"{row['best_abs_error']:.6g} | {row['improvement']:.6g} | {row['counterexample']} |"
        )
    lines += [
        "",
        "## x-only sweep at L=60 (y=z=0)",
        "",
        "| metric | min | max | spread | baseline abs error | best x phase | improvement | counterexample |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    spread_by_metric = {row["metric"]: row for row in result["x_sweep_L60_spreads"]}
    for row in result["x_sweep_L60_summaries"]:
        spread = spread_by_metric[row["metric"]]
        lines.append(
            f"| {row['metric']} | {spread['min']:.12g} | {spread['max']:.12g} | {spread['spread']:.6g} | "
            f"{row['baseline_abs_error']:.6g} | {row['best_phase'][0]:.3f} | {row['improvement']:.6g} | {row['counterexample']} |"
        )
    lines += [
        "",
        "## Interpretation and limits",
        "",
        "- A counterexample means the X01 baseline is not the best sampled phase for that metric; it does not prove a hydrodynamic C_T improvement.",
        "- The 8-level grid is finite. A best sampled phase is not proven to be the continuous global optimum.",
        "- Projected area and staircase face area are geometry diagnostics only; no pressure/friction decomposition is used.",
        "- The analytic profile is treated as the reference; transcription of the underlying offset table is outside this audit.",
        f"- Verdict: **{result['verdict']}**; pending independent review.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src:. python3 tools/suboff_accuracy/x04_longitudinal_phase_audit.py --out docs/suboff_accuracy/X04_longitudinal_phase_audit.json --md docs/suboff_accuracy/X04_longitudinal_phase_audit.md",
        "PYTHONPATH=src:. python3 tools/suboff_accuracy/x04_longitudinal_phase_audit.py --check",
        "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x04_test_longitudinal_phase_audit.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/suboff_accuracy/X04_longitudinal_phase_audit.json"))
    parser.add_argument("--md", type=Path, default=Path("docs/suboff_accuracy/X04_longitudinal_phase_audit.md"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    result = run_audit()
    if args.check:
        archived = json.loads(args.out.read_text(encoding="utf-8"))
        if archived != result:
            raise SystemExit("evidence mismatch: rerun without --check to regenerate")
        if result["verdict"] != "PASS":
            raise SystemExit("audit gates failed")
        print(
            json.dumps(
                {
                    "verdict": result["verdict"],
                    "max_replay_relative_difference": result["max_replay_relative_difference"],
                    "full_grid_rows": len(result["full_grid_L40"]),
                    "x_sweep_rows": len(result["x_sweep_L60"]),
                    "counterexamples": len(result["counterexamples"]),
                },
                ensure_ascii=False,
            )
        )
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.md.write_text(_markdown(result), encoding="utf-8")
    print(json.dumps({"verdict": result["verdict"], "out": str(args.out), "md": str(args.md)}, ensure_ascii=False))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
