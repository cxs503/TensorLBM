#!/usr/bin/env python3
"""X91 - adversarial two-dimensional axis-phase audit of X01 geometry claims.

The X01 audit sampled four diagonal axis phases ``(0, 0), (0.25, 0.25),
(0.5, 0.5), (0.75, 0.75)``.  An axisymmetric voxel hull has two independent
transverse phases, so this tool enumerates the full 8 x 8 phase grid at L=40
and L=120 and replays the archived diagonal phases at L=40/120/240.

Voxel masks are built through the production mask path.  Face enumeration and
all phase comparisons are implemented here independently of X01's
``voxel_metrics``.  The analytic profile/slope and the analytic area/volume
reference are shared with X01 so that the audit isolates phase coverage rather
than re-litigating the analytic quadrature.  That independence limitation is
recorded in the evidence.

No solver step, force history, C_T, stationarity claim, or remote job is used.

Usage::

    PYTHONPATH=src:. python3 tools/suboff_accuracy/x91_phase_audit.py \
        --out docs/suboff_accuracy/X91_phase_audit.json \
        --md docs/suboff_accuracy/X91_phase_audit.md
    PYTHONPATH=src:. python3 tools/suboff_accuracy/x91_phase_audit.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensorlbm.suboff_cad import (
    _BOW_END_FT,
    _MID_END_FT,
    _SUBOFF_L_FT,
    SuboffConfig,
    SuboffHullType,
    build_suboff_mask,
)
from tools.suboff_accuracy.x01_geometry_fidelity import profile_ft

LANE = "X91"
TASK_KEY = "theme-suboff-1229-2020-68"
REVIEWED_X01_COMMIT = "1202951e13c29b5898c745b9d7f9e5aa2e1f2edb"
X01_JSON = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
X01_TOOL = Path("tools/suboff_accuracy/x01_geometry_fidelity.py")
PHASES = tuple(i / 8.0 for i in range(8))
GRID_LENGTHS = (40.0, 120.0)
REPLAY_LENGTHS = (40.0, 120.0, 240.0)
DIAGONAL_PHASES = (0.0, 0.25, 0.5, 0.75)
BASELINE_PHASE = (0.25, 0.25)
METRICS = ("volume_ratio", "midbody_radius_ratio", "area_proj_ratio", "area_face_ratio")
ARCHIVE_METRICS = ("volume_ratio", "midbody_radius_ratio", "area_proj_ratio")
COUNTEREXAMPLE_MIN_COUNT = 2
IMPROVEMENT_MIN = 0.001
REPRO_TOL = 1e-12


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _face_weight(slope: float, azimuth: np.ndarray) -> np.ndarray:
    """Independent implementation of reciprocal analytic-normal L1 weight."""
    if not math.isfinite(slope):
        return np.ones_like(azimuth)
    return math.sqrt(1.0 + slope * slope) / (abs(slope) + azimuth)


def _azimuth_factor(l1: np.ndarray, radius: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(radius > 1e-12, l1 / np.maximum(radius, 1e-30), 4.0 / math.pi)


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


def phase_metrics(
    length: float,
    offset_y: float,
    offset_z: float,
    *,
    analytic_volume: float,
    analytic_area: float,
) -> dict[str, Any]:
    """Compute voxel geometry for one transverse axis phase.

    The face walk deliberately does not call X01's ``voxel_metrics``.  It uses
    the same production mask and the same analytic normal, but independently
    enumerates lateral and axial exposed faces and accumulates their weights.
    """
    if length <= 0.0:
        raise ValueError("length must be positive")
    if not (math.isfinite(offset_y) and math.isfinite(offset_z)):
        raise ValueError("axis phases must be finite")
    if analytic_volume <= 0.0 or analytic_area <= 0.0:
        raise ValueError("analytic references must be positive")

    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    cx = 0.35 * nx
    cy = ny / 2.0 + offset_y
    cz = nz / 2.0 + offset_z
    cfg = SuboffConfig()
    radius = cfg.r_over_l * length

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
    slope_col = slope_col_ft * cfg.r_over_l * _SUBOFF_L_FT
    xi_half = (x_lu + 0.5 - x_bow) / length
    _, slope_half_ft = profile_ft(xi_half * _SUBOFF_L_FT)
    slope_half = slope_half_ft * cfg.r_over_l * _SUBOFF_L_FT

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
    mid_cols = np.nonzero(np.isclose(r_col, radius, rtol=0.0, atol=1e-9 * max(radius, 1.0)))[0]
    mid_cols = mid_cols[(mid_cols >= x_lo) & (mid_cols <= x_hi)]
    if mid_cols.size == 0:
        raise ValueError("no parallel-midbody columns")
    equivalent_radii = np.sqrt(counts[mid_cols] / math.pi)
    midbody_radius_ratio = float(equivalent_radii.mean() / radius)
    n_faces = n_lateral + n_axial

    return {
        "length_lu": float(length),
        "offset_y": float(offset_y),
        "offset_z": float(offset_z),
        "cells": cells,
        "volume_ratio": float(cells / analytic_volume),
        "midbody_radius_ratio": midbody_radius_ratio,
        "area_proj_ratio": float(projected_area / analytic_area),
        "area_face_ratio": float(n_faces / analytic_area),
        "faces_lateral": n_lateral,
        "faces_axial": n_axial,
    }


def _relative_difference(a: float, b: float) -> float:
    return abs(a / b - 1.0)


def _best_rows(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    baseline = next(r for r in rows if r["offset_y"] == BASELINE_PHASE[0] and r["offset_z"] == BASELINE_PHASE[1])
    best = min(rows, key=lambda r: (abs(r[metric] - 1.0), r["offset_y"], r["offset_z"]))
    baseline_error = abs(baseline[metric] - 1.0)
    best_error = abs(best[metric] - 1.0)
    return {
        "metric": metric,
        "baseline_phase": list(BASELINE_PHASE),
        "baseline_value": baseline[metric],
        "baseline_abs_error": baseline_error,
        "best_phase": [best["offset_y"], best["offset_z"]],
        "best_value": best[metric],
        "best_abs_error": best_error,
        "improvement": baseline_error - best_error,
        "counterexample": bool(baseline_error - best_error > 1e-6),
        "magnitude_gate": bool(baseline_error - best_error >= IMPROVEMENT_MIN),
    }


def run_audit() -> dict[str, Any]:
    archive = json.loads(X01_JSON.read_text(encoding="utf-8"))
    archive_ladder = {float(r["length_lu"]): r for r in archive["voxel_ladder"]}

    replay: list[dict[str, Any]] = []
    replay_differences: list[dict[str, Any]] = []
    for length in REPLAY_LENGTHS:
        ref = archive_ladder[length]
        archived_rows = archive["phase_scan"][f"L{int(length)}"]
        for archived in archived_rows:
            offset = float(archived["phase_offset"])
            measured = phase_metrics(
                length,
                offset,
                offset,
                analytic_volume=float(ref["volume_analytic_lu3"]),
                analytic_area=float(ref["area_analytic_lu2"]),
            )
            replay.append(measured)
            for metric in ARCHIVE_METRICS:
                replay_differences.append(
                    {
                        "length_lu": length,
                        "phase": [offset, offset],
                        "metric": metric,
                        "archived": float(archived[metric]),
                        "measured": measured[metric],
                        "relative_difference": _relative_difference(
                            measured[metric], float(archived[metric])
                        ),
                    }
                )

    grids: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    for length in GRID_LENGTHS:
        ref = archive_ladder[length]
        rows = [
            phase_metrics(
                length,
                offset_y,
                offset_z,
                analytic_volume=float(ref["volume_analytic_lu3"]),
                analytic_area=float(ref["area_analytic_lu2"]),
            )
            for offset_y in PHASES
            for offset_z in PHASES
        ]
        grids[f"L{int(length)}"] = rows
        for metric in METRICS:
            summary = _best_rows(rows, metric)
            summary["length_lu"] = float(length)
            summaries.append(summary)

    max_replay_difference = max(r["relative_difference"] for r in replay_differences)
    counterexamples = [r for r in summaries if r["counterexample"]]
    magnitude_gates = [r for r in summaries if r["magnitude_gate"]]
    gates = {
        "archive_reproduction": bool(max_replay_difference <= REPRO_TOL),
        "grid_completeness": bool(
            all(len(grids[f"L{int(length)}"]) == len(PHASES) ** 2 for length in GRID_LENGTHS)
        ),
        "counterexample_count": bool(len(counterexamples) >= COUNTEREXAMPLE_MIN_COUNT),
        "predicted_magnitude": bool(len(magnitude_gates) >= COUNTEREXAMPLE_MIN_COUNT),
        "all_finite": bool(
            all(
                math.isfinite(float(row[metric]))
                for rows in grids.values()
                for row in rows
                for metric in METRICS
            )
        ),
    }
    return {
        "schema": "suboff-acc/x91-phase-audit/v1",
        "lane": LANE,
        "task_key": TASK_KEY,
        "reviewed_x01_commit": REVIEWED_X01_COMMIT,
        "source": {
            "path": str(X01_JSON),
            "sha256": _sha256(X01_JSON),
            "tool_path": str(X01_TOOL),
            "tool_sha256": _sha256(X01_TOOL),
        },
        "method": {
            "phase_values": list(PHASES),
            "grid_lengths": list(GRID_LENGTHS),
            "replay_lengths": list(REPLAY_LENGTHS),
            "baseline_phase": list(BASELINE_PHASE),
            "metrics": list(METRICS),
            "archive_metrics": list(ARCHIVE_METRICS),
            "counterexample_min_count": COUNTEREXAMPLE_MIN_COUNT,
            "improvement_min": IMPROVEMENT_MIN,
            "reproduction_tolerance": REPRO_TOL,
            "mask_path": "production build_suboff_mask bare-hull path",
            "analytic_reference": "X01 archived analytic area and volume; shared profile_ft slope",
        },
        "independence_limitations": [
            "Same implementing agent; no second model or external reviewer has repeated this audit.",
            "Production mask construction and analytic normal are shared with X01; face enumeration and phase analysis are independent.",
            "No solver, force, C_T, stationarity, grid-convergence, or experimental-accuracy claim is made.",
        ],
        "archive_replay": replay,
        "archive_replay_differences": replay_differences,
        "max_archive_relative_difference": max_replay_difference,
        "phase_grids": grids,
        "summaries": summaries,
        "counterexample_count": len(counterexamples),
        "magnitude_gate_count": len(magnitude_gates),
        "gates": gates,
        "disposition": (
            "request changes to the X01 phase recommendation"
            if gates["archive_reproduction"]
            and gates["grid_completeness"]
            and gates["counterexample_count"]
            else "insufficient evidence; retain X01 recommendation pending further phase coverage"
        ),
    }


def _scientific_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in audit.items() if k != "generated_at"}


def compare_evidence(audit: dict[str, Any], path: Path) -> dict[str, Any]:
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {
        "passed": _scientific_payload(audit) == _scientific_payload(stored),
        "stored_schema": stored.get("schema"),
        "measured_schema": audit.get("schema"),
        "same_keys": set(_scientific_payload(audit)) == set(_scientific_payload(stored)),
    }


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    lines = [
        "# X91 - adversarial 2D axis-phase audit of X01",
        "",
        f"Reviewed X01 commit: `{audit['reviewed_x01_commit']}`.",
        "",
        "## Scope and independence",
        "",
        "- Replayed all 12 archived diagonal phase rows at L=40/120/240 with independent face enumeration.",
        "- Enumerated 64 y/z phases at each of L=40 and L=120.",
        "- Shared with X01: production mask path, analytic profile/slope, and archived analytic area/volume.",
        "- Independent here: exposed-face walk, phase grid, best-phase search, and claim disposition.",
        "- Same-agent review; no external reviewer. No solver run, force history, C_T, or stationarity result.",
        "",
        "## Predeclared gates",
        "",
        "| gate | result | key number |",
        "|---|---|---:|",
        f"| archive reproduction <= {REPRO_TOL:g} | {audit['gates']['archive_reproduction']} | {audit['max_archive_relative_difference']:.3e} |",
        f"| 64 phases at both lengths | {audit['gates']['grid_completeness']} | 2/2 |",
        f"| >= {COUNTEREXAMPLE_MIN_COUNT} counterexample combinations | {audit['gates']['counterexample_count']} | {audit['counterexample_count']} |",
        f"| >= {COUNTEREXAMPLE_MIN_COUNT} improvements >= {IMPROVEMENT_MIN:g} | {audit['gates']['predicted_magnitude']} | {audit['magnitude_gate_count']} |",
        f"| all grid metrics finite | {audit['gates']['all_finite']} | true |",
        "",
        "## Baseline versus full-grid optimum",
        "",
        "| L | metric | (0.25,0.25) value | baseline abs error | best phase | best value | best abs error | improvement | counterexample |",
        "|---:|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for row in audit["summaries"]:
        lines.append(
            f"| {int(row['length_lu'])} | {row['metric']} | {row['baseline_value']:.12g} | "
            f"{row['baseline_abs_error']:.6g} | ({row['best_phase'][0]:g}, {row['best_phase'][1]:g}) | "
            f"{row['best_value']:.12g} | {row['best_abs_error']:.6g} | "
            f"{row['improvement']:.6g} | {row['counterexample']} |"
        )
    lines.extend(
        [
            "",
            "## Phase spread",
            "",
            "| L | metric | min | max | max-min |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for length in GRID_LENGTHS:
        rows = audit["phase_grids"][f"L{int(length)}"]
        for metric in METRICS:
            values = [float(r[metric]) for r in rows]
            lines.append(
                f"| {int(length)} | {metric} | {min(values):.12g} | {max(values):.12g} | {max(values)-min(values):.6g} |"
            )
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{audit['disposition']}.**",
            "",
            "The diagonal four-phase sample is not a complete two-dimensional phase design. "
            "The table above identifies whether the specific quarter-cell diagonal recommendation "
            "is dominated by another sampled phase and by how much.",
            "",
            "## Interpretation limits",
            "",
            "- Geometry ratios are deterministic voxel accounting, not hydrodynamic errors.",
            "- The 8 x 8 grid is finite; a best sampled phase is not proven to be the continuous global optimum.",
            "- No pressure/friction decomposition is used.",
            "- Status: pending independent review.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x91_phase_audit.py --out docs/suboff_accuracy/X91_phase_audit.json --md docs/suboff_accuracy/X91_phase_audit.md",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x91_phase_audit.py --check",
            "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x91_test_phase_audit.py",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/suboff_accuracy/X91_phase_audit.json"))
    parser.add_argument("--md", type=Path, default=Path("docs/suboff_accuracy/X91_phase_audit.md"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit = run_audit()
    if args.check:
        result = compare_evidence(audit, args.out)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0 if result["passed"] else 1
    from datetime import datetime, timezone

    audit["generated_at"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(audit, args.md)
    print(
        json.dumps(
            {
                "max_archive_relative_difference": audit["max_archive_relative_difference"],
                "counterexample_count": audit["counterexample_count"],
                "magnitude_gate_count": audit["magnitude_gate_count"],
                "gates": audit["gates"],
                "disposition": audit["disposition"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if all(audit["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
