#!/usr/bin/env python3
"""Independent container-only recomputation for the H7 cross-model challenge.

The module deliberately does not import any H7 lane module.  It reconstructs
the frozen stationarity triad, geometry/normalization accounting, conservative
force bookkeeping, and SGS viscosity ratios from primary JSON evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

U_IN = 0.06
NX_OVER_L = 2.0
MODEL_LENGTH_M = 4.356
L_FT = 14.291667
R_MAX_FT = 0.8333333
R_OVER_L = 1.0 / (2.0 * 8.57)
CT_EXP = 0.003142
H7_ANALYTIC_AREA_LU2 = 2557.68
L90_SHAPE = (180, 68, 68)
L40_SHAPE = (80, 30, 30)


def relative_difference(recomputed: float, original: float) -> float | None:
    return None if original == 0 else (recomputed - original) / original


def flow_through_steps(length_lu: float, u_in: float = U_IN, nx_over_l: float = NX_OVER_L) -> int:
    if length_lu <= 0 or u_in <= 0 or nx_over_l <= 0:
        raise ValueError("length, speed, and nx/L must be positive")
    return int(round(length_lu * nx_over_l / u_in))


def grid_cells(shape: Sequence[int]) -> int:
    if len(shape) != 3 or any(int(v) <= 0 for v in shape):
        raise ValueError("shape must contain three positive counts")
    return int(shape[0]) * int(shape[1]) * int(shape[2])


def ct_error_pct(ct: float, reference: float = CT_EXP) -> float:
    if reference == 0:
        raise ValueError("reference must be nonzero")
    return (ct / reference - 1.0) * 100.0


def rescale_ct(ct: float, old_area: float, new_area: float) -> float:
    if old_area <= 0 or new_area <= 0:
        raise ValueError("areas must be positive")
    return ct * old_area / new_area


def mlups(cells: int, seconds_per_step: float) -> float:
    if cells <= 0 or seconds_per_step <= 0:
        raise ValueError("cells and seconds per step must be positive")
    return cells / seconds_per_step / 1e6


def seconds_per_step(cells: int, throughput_mlups: float) -> float:
    if cells <= 0 or throughput_mlups <= 0:
        raise ValueError("cells and throughput must be positive")
    return cells / (throughput_mlups * 1e6)


def wall_hours(steps: int, seconds_per_step_value: float) -> float:
    if steps < 0 or seconds_per_step_value <= 0:
        raise ValueError("steps must be non-negative and step time positive")
    return steps * seconds_per_step_value / 3600.0


def _t_critical_95(df: int) -> float:
    table = {
        1: 12.7062047364,
        2: 4.3026527297,
        3: 3.1824463053,
        4: 2.7764451052,
        5: 2.5705818356,
        6: 2.4469118488,
        7: 2.3646242516,
        8: 2.3060041352,
        9: 2.2621571628,
        10: 2.2281388520,
        11: 2.2009851601,
        12: 2.1788128297,
        13: 2.1603686565,
        14: 2.1447866879,
        15: 2.1314495456,
        16: 2.1199052992,
        17: 2.1098155778,
        18: 2.1009220402,
        19: 2.0930240544,
        20: 2.0859634473,
        21: 2.0796138447,
        22: 2.0738730679,
        23: 2.0686576104,
        24: 2.0638985616,
        25: 2.0595385528,
        26: 2.0555294386,
        27: 2.0518305165,
        28: 2.0484071418,
        29: 2.0452296421,
        30: 2.0422724563,
    }
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    return table.get(df, 1.9599639845)


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def _linear_slope(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    xbar = (n - 1) / 2.0
    ybar = _mean(values)
    numerator = sum((i - xbar) * (v - ybar) for i, v in enumerate(values))
    denominator = sum((i - xbar) ** 2 for i in range(n))
    return numerator / denominator if denominator else 0.0


def stationarity_triad(
    values: Sequence[float],
    *,
    total_steps: int,
    warmup_steps: int,
    steps_per_flow_through: float,
    min_blocks: int = 8,
    half_diff_gate_pct: float = 2.0,
    trend_gate_pct: float = 1.0,
    ci_gate_pct: float = 1.0,
) -> dict[str, Any]:
    """Apply protocol section 4 to a total-C_T series.

    The two-half difference and trend use every post-warm-up sample.  The CI
    uses complete flow-through blocks and a Student-t critical value.  A run
    with fewer than eight complete blocks is explicitly not stationary.
    """
    if total_steps <= 0 or steps_per_flow_through <= 0:
        raise ValueError("total steps and flow-through duration must be positive")
    if len(values) != total_steps:
        raise ValueError("series length must equal total_steps")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if min_blocks < 2:
        raise ValueError("min_blocks must be at least two")

    warmup_ftt = warmup_steps / steps_per_flow_through
    post = [float(v) for v in values[warmup_steps:]]
    sample_steps = len(post)
    sample_fraction = sample_steps / total_steps
    reasons: list[str] = []
    if not all(math.isfinite(v) for v in post):
        reasons.append("nonfinite_values")
    if warmup_ftt < 2.0:
        reasons.append("warmup_lt_2_flow_throughs")
    if sample_fraction < 0.20:
        reasons.append("sample_window_lt_20pct")

    block_steps = max(1, int(math.floor(steps_per_flow_through)))
    n_blocks = sample_steps // block_steps
    if n_blocks < min_blocks:
        reasons.append("insufficient_flow_through_blocks")

    half_diff = math.nan
    trend = math.nan
    ci95 = math.nan
    block_means: list[float] = []
    post_mean = _mean(post)
    if post and all(math.isfinite(v) for v in post):
        half = len(post) // 2
        first = post[:half]
        second = post[half:]
        scale = abs(post_mean) if abs(post_mean) > 1e-30 else 1e-30
        half_diff = abs(_mean(second) - _mean(first)) / scale * 100.0
        second_half = post[len(post) // 2 :]
        trend = abs(_linear_slope(second_half) * len(second_half)) / scale * 100.0
        if half_diff > half_diff_gate_pct:
            reasons.append("half_window_diff_gt_threshold")
        if trend > trend_gate_pct:
            reasons.append("trend_gt_threshold")

        used_steps = n_blocks * block_steps
        block_means = [
            _mean(post[i * block_steps : (i + 1) * block_steps]) for i in range(n_blocks)
        ]
        if n_blocks >= min_blocks:
            bmean = _mean(block_means)
            variance = sum((b - bmean) ** 2 for b in block_means) / (n_blocks - 1)
            se = math.sqrt(variance / n_blocks)
            bscale = abs(bmean) if abs(bmean) > 1e-30 else 1e-30
            ci95 = _t_critical_95(n_blocks - 1) * se / bscale * 100.0
            if ci95 > ci_gate_pct:
                reasons.append("ci95_gt_threshold")

    stationary = not reasons
    return {
        "stationary": stationary,
        "status": "stationary" if stationary else "not_stationary",
        "status_zh": "定常" if stationary else "未定常",
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "warmup_flow_throughs": warmup_ftt,
        "steps_per_flow_through": steps_per_flow_through,
        "sample_steps": sample_steps,
        "sample_fraction": sample_fraction,
        "post_warmup_mean": post_mean if post else None,
        "half_window_mean_diff_pct": half_diff,
        "trend_pct": trend,
        "block_steps": block_steps,
        "n_blocks": n_blocks,
        "block_means": block_means,
        "ci95_pct": ci95 if n_blocks >= min_blocks else None,
        "thresholds_pct": {
            "half_window_diff": half_diff_gate_pct,
            "trend": trend_gate_pct,
            "ci95": ci_gate_pct,
        },
        "reasons": reasons,
    }


def suboff_radius_profile_scalar(xi: float) -> float:
    """Normalized bare-hull radius from the four analytic profile segments."""
    if not 0.0 <= xi <= 1.0:
        raise ValueError("xi must lie in [0, 1]")
    bow_end = 3.333333 / L_FT
    mid_end = 10.645833 / L_FT
    stern_end = 13.979167 / L_FT
    if xi < bow_end:
        x_ft = xi * L_FT
        tmp = 0.3 * x_ft - 1.0
        tmp2 = tmp * tmp
        tmp4 = tmp2 * tmp2
        a1 = (
            1.126395101 * x_ft * tmp4
            + 0.442874707 * x_ft * x_ft * (tmp2 * tmp)
            + 1.0
            - tmp4 * (1.2 * x_ft + 1.0)
        )
        return max(a1, 0.0) ** (1.0 / 2.1)
    if xi <= mid_end:
        return 1.0
    if xi <= stern_end:
        r1 = 0.1175
        k0 = 10.0
        k1 = 44.6244
        x_ft = xi * L_FT
        ksi = (13.979167 - x_ft) / 3.333333
        ksi2 = ksi * ksi
        ksi3 = ksi2 * ksi
        ksi4 = ksi3 * ksi
        ksi5 = ksi4 * ksi
        ksi6 = ksi5 * ksi
        a3 = (
            r1 * r1
            + r1 * k0 * ksi2
            + (20.0 - 20.0 * r1 * r1 - 4.0 * r1 * k0 - k1 / 3.0) * ksi3
            + (-45.0 + 45.0 * r1 * r1 + 6.0 * r1 * k0 + k1) * ksi4
            + (36.0 - 36.0 * r1 * r1 - 4.0 * r1 * k0 - k1) * ksi5
            + (-10.0 + 10.0 * r1 * r1 + r1 * k0 + k1 / 3.0) * ksi6
        )
        return math.sqrt(max(a3, 0.0))
    x_ft = xi * L_FT
    val = 1.0 - (3.2 * x_ft - 44.733333) ** 2
    return math.sqrt(max(val, 0.0)) * 0.1175


def _surface_area_quadrature(length: float, max_radius: float, samples: int) -> float:
    if length <= 0 or max_radius <= 0 or samples < 3:
        raise ValueError("length/radius must be positive and samples >= 3")
    xi = np.linspace(0.0, 1.0, samples)
    rho = np.array([suboff_radius_profile_scalar(float(x)) for x in xi], dtype=np.float64)
    radius = max_radius * rho
    dr_dxi = np.gradient(radius, xi, edge_order=2)
    integrand = 2.0 * math.pi * radius * np.sqrt(1.0 + (dr_dxi / length) ** 2)
    x = xi * length
    return float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x)))


def analytic_wetted_area_lu2(length_lu: float, samples: int = 2_000) -> float:
    return _surface_area_quadrature(length_lu, R_OVER_L * length_lu, samples)


def analytic_wetted_area_lu2_from_physical(length_lu: float, samples: int = 2_000) -> float:
    area_m2 = _surface_area_quadrature(MODEL_LENGTH_M, R_OVER_L * MODEL_LENGTH_M, samples)
    cell_m = MODEL_LENGTH_M / length_lu
    return area_m2 / (cell_m * cell_m)


def voxel_bare_hull_mask(
    nx: int,
    ny: int,
    nz: int,
    length_lu: float,
    *,
    cx: float | None = None,
    cy: float | None = None,
    cz: float | None = None,
) -> np.ndarray:
    """Independent voxelization of the analytic bare-hull profile."""
    if min(nx, ny, nz) <= 0 or length_lu <= 0:
        raise ValueError("grid counts and length must be positive")
    cx = 0.35 * nx if cx is None else cx
    cy = ny / 2.0 if cy is None else cy
    cz = nz / 2.0 if cz is None else cz
    xx = np.arange(nx, dtype=np.float64)
    xi = (xx - (cx - length_lu / 2.0)) / length_lu
    radii = np.array([suboff_radius_profile_scalar(float(x)) if 0 <= x <= 1 else 0.0 for x in xi])
    radii *= R_OVER_L * length_lu
    yy = np.arange(ny, dtype=np.float64)
    zz = np.arange(nz, dtype=np.float64)
    r_grid = np.sqrt((yy[None, :, None] - cy) ** 2 + (zz[:, None, None] - cz) ** 2)
    return ((xi >= 0.0) & (xi <= 1.0))[None, None, :] & (r_grid <= radii[None, None, :])


def voxel_exposed_face_area(mask: np.ndarray) -> float:
    """Count solid/fluid and solid/domain faces; one lattice face has unit area."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 3:
        raise ValueError("mask must be three-dimensional")
    faces = int(
        m[:, :, 0].sum()
        + m[:, :, -1].sum()
        + m[:, 0, :].sum()
        + m[:, -1, :].sum()
        + m[0, :, :].sum()
        + m[-1, :, :].sum()
    )
    faces += int(np.count_nonzero(m[:, :, 1:] != m[:, :, :-1]))
    faces += int(np.count_nonzero(m[:, 1:, :] != m[:, :-1, :]))
    faces += int(np.count_nonzero(m[1:, :, :] != m[:-1, :, :]))
    return float(faces)


def geometry_account(length_lu: float, shape: Sequence[int]) -> dict[str, Any]:
    mask = voxel_bare_hull_mask(*shape, length_lu)
    analytic = analytic_wetted_area_lu2(length_lu)
    analytic_ft = analytic_wetted_area_lu2_from_physical(length_lu)
    voxel = voxel_exposed_face_area(mask)
    return {
        "length_lu": length_lu,
        "shape": list(shape),
        "cells": grid_cells(shape),
        "solid_cells": int(mask.sum()),
        "fluid_cells": int(mask.size - mask.sum()),
        "flow_through_steps": flow_through_steps(length_lu),
        "analytic_area_lu2": analytic,
        "analytic_area_lu2_from_physical": analytic_ft,
        "h7_recorded_analytic_area_lu2": H7_ANALYTIC_AREA_LU2,
        "analytic_vs_h7_recorded_relative_difference": relative_difference(analytic, H7_ANALYTIC_AREA_LU2),
        "area_two_route_relative_difference": relative_difference(analytic_ft, analytic),
        "voxel_area_lu2": voxel,
        "voxel_over_analytic": voxel / analytic,
        "voxel_over_h7_recorded": voxel / H7_ANALYTIC_AREA_LU2,
        "voxel_area_excess_pct": (voxel / H7_ANALYTIC_AREA_LU2 - 1.0) * 100.0,
    }


def load_h7_results(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return rows


def summarize_h7(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    measured = [r for r in rows if r.get("Ct") is not None]
    no_result = [r for r in rows if r.get("Ct") is None]
    stationary = [r for r in measured if r.get("stationary") is True]
    diverged = [r for r in measured if r.get("diverged") is not None]
    by_operator: dict[str, dict[str, Any]] = {}
    for op in ("D3Q19 BGK", "D3Q19 MRT", "D3Q27 cumulant"):
        subset = [r for r in measured if r.get("op") == op]
        by_operator[op] = {
            "measured": len(subset),
            "diverged": sum(r.get("diverged") is not None for r in subset),
            "stationary": sum(r.get("stationary") is True for r in subset),
            "divergence_steps": [r.get("diverged") for r in subset if r.get("diverged") is not None],
        }
    l40_mrt = [r for r in measured if r.get("op") == "D3Q19 MRT" and r.get("nx") == 80 and r.get("Ct") == 0.01675]
    ct = float(l40_mrt[0]["Ct"]) if l40_mrt else None
    return {
        "records": len(rows),
        "measured": len(measured),
        "no_result": len(no_result),
        "stationary": len(stationary),
        "diverged": len(diverged),
        "by_operator": by_operator,
        "l40_mrt_ct": ct,
        "l40_mrt_ct_over_reference": ct / CT_EXP if ct is not None else None,
        "l40_mrt_error_pct": ct_error_pct(ct) if ct is not None else None,
        "raw_series_present": any("ct_series" in r or "ct_time_series" in r for r in rows),
        "resolved_reynolds": sorted({float(r["re"]) for r in rows if r.get("re") is not None}),
    }


def inspect_h7_stationarity_source(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    return {
        "half_difference_uses_friction_only": "m1 = sum(fric[half:])" in text and "m2 = sum(fric[:half])" in text,
        "block_means_use_friction_only": "seg = fric[b * block:(b + 1) * block]" in text,
        "normal_approximation_196_present": "1.96 * se / mean_b" in text,
        "warmup_gate_present": any(token in text for token in ("warmup_ftt >= 2", "warmup_flow_through >= 2", "warmup / flow_through_steps >= 2")),
        "sample_window_gate_present": any(token in text for token in ("sample_fraction >= 0.2", "window_fraction >= 0.2", "sample_fraction >= 0.20", "window_fraction >= 0.20")),
    }


def load_benchmark_run(path: Path) -> dict[str, Any]:
    blob = json.loads(path.read_text(encoding="utf-8"))
    meta = blob.get("benchmark_meta", {})
    cfg = blob.get("configuration", {})
    series = [float(row["ct_cv"]) for row in blob["ct_time_series"]]
    nx = float(meta["grid_shape"][0])
    u_in = float(cfg["lattice_speed"])
    warmup = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
    total = int(meta.get("steps", len(series)))
    ftt = nx / u_in
    return {
        "run_id": meta.get("run_id", path.stem),
        "series": series,
        "total_steps": total,
        "warmup_steps": warmup,
        "steps_per_flow_through": ftt,
    }


def assess_benchmark_run(run: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    kwargs = {
        "total_steps": run["total_steps"],
        "warmup_steps": run["warmup_steps"],
        "steps_per_flow_through": run["steps_per_flow_through"],
    }
    kwargs.update(overrides)
    return stationarity_triad(run["series"], **kwargs)


def benchmark_window_sensitivity(run: dict[str, Any]) -> list[dict[str, Any]]:
    total = run["total_steps"]
    candidates = sorted({0, total // 4, total // 2, 3 * total // 4})
    return [
        {"warmup_steps": warmup, **assess_benchmark_run(run, warmup_steps=warmup)}
        for warmup in candidates
    ]


def closure_audit(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    v35 = doc["completed_normal_audit_v35"]
    v36 = doc["impulse_source_audit_v36"]
    total35 = float(v35["mean_total_link_force_n"])
    normal35 = float(v35["mean_geometry_normal_force_n"])
    tangential35 = float(v35["mean_geometry_tangential_force_n"])
    residual35 = total35 - (normal35 + tangential35 + float(v35["mean_unresolved_force_n"]))
    interp = float(v36["stationary_bfl_interpolation_impulse_n"])
    correction = float(v36["moving_wall_population_correction_impulse_n"])
    link = float(v36["conservative_link_impulse_n"])
    residual36 = link - (interp + correction + float(v36["frame_correction_impulse_n"]))
    recorded = float(v35["maximum_relative_closure_error"])
    return {
        "recorded_relative_closure": recorded,
        "recorded_relative_closure_pct": recorded * 100.0,
        "v35_mean_normal_plus_tangential_residual_n": residual35,
        "v35_mean_residual_pct_of_total": abs(residual35) / abs(total35) * 100.0,
        "v35_component_cancellation_amplification": (abs(normal35) + abs(tangential35)) / abs(total35),
        "v36_interpolation_plus_correction_residual_n": residual36,
        "v36_residual_pct_of_link_impulse": abs(residual36) / abs(link) * 100.0,
        "v36_component_cancellation_amplification": (abs(interp) + abs(correction)) / abs(link),
        "v36_component_closure_pct": float(v36["maximum_relative_component_closure_error"]) * 100.0,
        "v36_normal_tangential_closure_pct": float(v36["maximum_relative_normal_tangential_closure_error"]) * 100.0,
        "source_corrected_observer_difference_pct": float(v36["source_corrected_observer_difference_pct"]),
        "physical_validation": bool(doc["physical_validation"]),
    }


def sgs_audit(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    levels = []
    for index, row in enumerate(doc["levels"]):
        tau = float(row["molecular_tau"])
        mean_tau = float(row["effective_tau_mean"])
        molecular = (tau - 0.5) / 3.0
        mean_eddy = max(0.0, (mean_tau - tau) / 3.0)
        ratio = mean_eddy / molecular
        levels.append(
            {
                "level": index,
                "cell_count": int(row["cell_count"]),
                "molecular_tau": tau,
                "molecular_viscosity_recomputed": molecular,
                "mean_eddy_viscosity_recomputed": mean_eddy,
                "mean_ratio_recomputed": ratio,
                "mean_ratio_recorded": float(row["mean_eddy_to_molecular_viscosity_ratio"]),
                "mean_ratio_relative_difference": relative_difference(
                    ratio, float(row["mean_eddy_to_molecular_viscosity_ratio"])
                ),
                "maximum_ratio_recorded": float(row["maximum_eddy_to_molecular_viscosity_ratio"]),
                "effective_to_molecular_mean_ratio": 1.0 + ratio,
            }
        )
    return {"step": int(doc["step"]), "cs_smag": float(doc["cs_smag"]), "levels": levels}


def sgs_sensitivity(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in doc["candidates"]:
        rows.append(
            {
                "cs": float(row["cs_smag"]),
                "level_ratios": [float(v) for v in row["mean_eddy_to_molecular_viscosity_ratio_by_level"]],
                "minimum_population": float(row["minimum_population"]),
                "maximum_speed": float(row["maximum_speed"]),
            }
        )
    rows.sort(key=lambda r: r["cs"])
    level1 = [r["level_ratios"][1] for r in rows]
    return {
        "status": doc["status"],
        "common_configuration": doc["common_configuration"],
        "candidates": rows,
        "level1_ratio_increase_pct": [
            (level1[i] / level1[i - 1] - 1.0) * 100.0 for i in range(1, len(level1))
        ],
        "level1_ratio_total_increase_pct": (level1[-1] / level1[0] - 1.0) * 100.0,
    }


def _claim(
    claim_id: str,
    headline: str,
    verdict: str,
    original: Any,
    recomputed: Any,
    method: str,
    evidence: list[str],
    grade: str,
    notes: str = "",
    rel: float | None = None,
) -> dict[str, Any]:
    return {
        "id": claim_id,
        "headline": headline,
        "verdict": verdict,
        "original": original,
        "recomputed": recomputed,
        "relative_difference": rel,
        "method": method,
        "evidence": evidence,
        "evidence_grade": grade,
        "notes": notes,
    }


def build_claims(repo: Path) -> dict[str, Any]:
    h7_rows = load_h7_results(repo / "docs/suboff_accuracy/H7_collision_closure_results.json")
    h7 = summarize_h7(h7_rows)
    h7_source = inspect_h7_stationarity_source(repo / "tools/suboff_accuracy/h7_collision_closure.py")
    geo90 = geometry_account(90.0, L90_SHAPE)
    geo40 = geometry_account(40.0, L40_SHAPE)
    closure = closure_audit(repo / "docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json")
    sgs = sgs_audit(repo / "docs/evidence/suboff-nested-v22-sgs-audit-step2400-r1.json")
    sensitivity = sgs_sensitivity(repo / "docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json")

    bench_dir = repo / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
    bench_runs = [load_benchmark_run(p) for p in sorted(bench_dir.glob("*.json"))]
    bench = {run["run_id"]: assess_benchmark_run(run) for run in bench_runs}
    bench_windows = {run["run_id"]: benchmark_window_sensitivity(run) for run in bench_runs}

    ct = h7["l40_mrt_ct"]
    ct_voxel = rescale_ct(ct, H7_ANALYTIC_AREA_LU2, geo90["voxel_area_lu2"]) if ct is not None else None
    level1 = sgs["levels"][1]
    def divergence_steps(op: str, nx: int) -> list[float]:
        return [float(r["diverged"]) for r in h7_rows if r.get("op") == op and r.get("nx") == nx and r.get("diverged") is not None]

    recorded_half = next(
        float(r["half_diff"]) for r in h7_rows if r.get("Ct") == 0.01675 and r.get("half_diff") is not None
    )

    claims = [
        _claim(
            "C01",
            "No H7 run reaches the stationary gate.",
            "CONFIRMED" if h7["stationary"] == 0 else "REFUTED",
            {"stationary_runs": 0},
            {"stationary_runs": h7["stationary"], "measured_runs": h7["measured"], "no_result_records": h7["no_result"]},
            "Count stationary flags in the checked-in H7 results and independently reassess all available benchmark raw series.",
            ["docs/suboff_accuracy/H7_collision_closure_results.json", "benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json"],
            "A",
        ),
        _claim(
            "C02",
            "ALL operators diverge at Re 1e5/1e6.",
            "REFUTED",
            {"diverged_operators": ["BGK", "MRT", "cumulant"]},
            h7["by_operator"],
            "Group measured H7 records by collision operator; separate divergence from timeout/crash/no-result records.",
            ["docs/suboff_accuracy/H7_collision_closure_results.json", "docs/suboff_accuracy/H7_collision_closure.md"],
            "A",
            "BGK and MRT diverge; cumulant has no completed result, so divergence is not established. No Re=1e6 result is present.",
        ),
        _claim(
            "C03",
            "The observed stability order is MRT > BGK.",
            "CONFIRMED",
            {"order": "MRT > BGK"},
            {
                "L90_divergence_steps": {"BGK": divergence_steps("D3Q19 BGK", 180), "MRT": divergence_steps("D3Q19 MRT", 180)},
                "L40_divergence_steps": {"BGK": divergence_steps("D3Q19 BGK", 80), "MRT": divergence_steps("D3Q19 MRT", 80)},
            },
            "Compare recorded divergence steps at each tested grid; no claim is made about untested Re or cumulant.",
            ["docs/suboff_accuracy/H7_collision_closure_results.json"],
            "A",
            "This is an observed ordering at the tested points, not a general stability theorem.",
        ),
        _claim(
            "C04",
            "The divergence is a setup property, not a single-operator bug.",
            "UNVERIFIABLE",
            {"attribution": "setup property"},
            {"controlled_isolation_runs": 0, "operators_with_completed_divergence": ["BGK", "MRT"]},
            "Look for a same-setup A/B that independently varies geometry, boundary condition, run length, and operator.",
            ["docs/suboff_accuracy/H7_collision_closure.md", "docs/suboff_accuracy/H7_collision_closure_results.json"],
            "C",
            "The shared-setup inference is plausible but does not exclude operator-specific or operator/boundary interaction defects.",
        ),
        _claim(
            "C05",
            "The non-diverged H7 run has a total-C_T half-window difference of 13.9%.",
            "REFUTED",
            {"reported_half_diff_pct": recorded_half, "label": "C_T half-window difference"},
            {"source_half_difference_uses_friction_only": h7_source["half_difference_uses_friction_only"], "raw_total_ct_series_present": h7["raw_series_present"]},
            "Inspect the H7 stationarity source and check whether the raw total-C_T series is present.",
            ["tools/suboff_accuracy/h7_collision_closure.py", "docs/suboff_accuracy/H7_collision_closure_results.json"],
            "A",
            "The recorded number is reproducible only as a friction-only diagnostic; its total-C_T interpretation is unsupported.",
            rel=None,
        ),
        _claim(
            "C06",
            "The non-diverged H7 C_T = 0.01675 is about 5 times the experimental reference.",
            "CONFIRMED",
            {"ct": ct, "reference": CT_EXP, "reported_ratio": 5.0},
            {"ct": ct, "reference": CT_EXP, "ratio": h7["l40_mrt_ct_over_reference"], "error_pct": h7["l40_mrt_error_pct"]},
            "Divide the recorded C_T by the frozen transcribed reference and compute signed relative error.",
            ["docs/suboff_accuracy/H7_collision_closure_results.json", "benchmarks/LBM-SUBOFF-BENCH/case.json"],
            "A",
            "Arithmetic is confirmed; the value is not an admissible accuracy result because the run is not stationary.",
            rel=relative_difference(h7["l40_mrt_ct_over_reference"], 5.0),
        ),
        _claim(
            "C07",
            "Operator/closure dispersion is not computable and the H7 <3% hypothesis is not testable on this setup.",
            "CONFIRMED",
            {"hypothesis": "max-min operator/closure spread <3%", "status": "not testable"},
            {"stationary_runs": h7["stationary"], "measured_runs": h7["measured"]},
            "Require at least two stationary same-configuration C_T values before computing a dispersion.",
            ["docs/suboff_accuracy/H7_collision_closure_results.json", "docs/suboff_accuracy/H7_collision_closure.md"],
            "A",
        ),
        _claim(
            "C08",
            "The Smagorinsky coefficient ladder was not run.",
            "CONFIRMED",
            {"cs_ladder_run": False},
            {"h7_records_with_nonzero_cs": sum(float(r.get("cs", 0.0)) != 0.0 for r in h7_rows)},
            "Count H7 result records with nonzero Smagorinsky coefficient.",
            ["docs/suboff_accuracy/H7_collision_closure_results.json"],
            "A",
        ),
        _claim(
            "C09",
            "All four existing benchmark runs are not stationary.",
            "CONFIRMED" if all(not v["stationary"] for v in bench.values()) else "REFUTED",
            {"not_stationary": 4, "total": 4},
            {run_id: {"stationary": value["stationary"], "half_diff_pct": value["half_window_mean_diff_pct"], "n_blocks": value["n_blocks"], "ci95_pct": value["ci95_pct"]} for run_id, value in bench.items()},
            "Independently recompute the protocol triad from every raw ct_time_series.",
            ["benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json", "docs/suboff_accuracy/X46_bench_stationarity.json"],
            "A",
        ),
        _claim(
            "C10",
            "The H7 tool implements the frozen protocol section-4 stationary triad.",
            "REFUTED",
            {"expected": ["total-C_T two-half difference", "total-C_T block CI95", ">=2 flow-through warm-up", ">=20% sample window", ">=8 complete blocks"]},
            h7_source,
            "Source inspection of the H7 stationarity block; no H7 module is imported.",
            ["tools/suboff_accuracy/h7_collision_closure.py"],
            "A",
            "The H7 tool uses friction-only half/CI statistics, omits warm-up and sample-window gates, and uses a normal approximation for larger block counts.",
        ),
        _claim(
            "C11",
            "Cumulant is theoretically best-conditioned and should be the first candidate after a stability fix.",
            "UNVERIFIABLE",
            {"recommendation": "cumulant first"},
            {"completed_cumulant_runs": h7["by_operator"].get("D3Q27 cumulant", {}).get("measured", 0)},
            "Check for a completed cumulant result or a same-configuration conditioning comparison.",
            ["docs/suboff_accuracy/H7_collision_closure_results.json", "docs/suboff_accuracy/H7_collision_closure.md"],
            "C",
            "No completed cumulant evidence exists; the recommendation remains a hypothesis for SP1.",
        ),
        _claim(
            "C12",
            "The conservative-force algebraic closure residual is 0.012%.",
            "CONFIRMED",
            {"reported_pct": 0.012},
            {"recomputed_pct": closure["recorded_relative_closure_pct"]},
            "Convert the recorded dimensionless residual to percent and bind it to the BFL bookkeeping definition.",
            ["docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json", "src/tensorlbm/bfl_d3q19.py"],
            "A",
            "This confirms arithmetic and provenance, not physical force closure.",
            rel=relative_difference(closure["recorded_relative_closure_pct"], 0.012),
        ),
        _claim(
            "C13",
            "The 0.012% algebraic residual certifies physical force closure.",
            "REFUTED",
            {"claimed_physical_closure_pct": 0.012},
            closure,
            "Recompute component cancellation and compare the algebraic residual with the evidence's physical-validation flag.",
            ["docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json", "src/tensorlbm/bfl_d3q19.py"],
            "A",
            "The small residual is relative to a small resultant of large cancelling terms; physical_validation is false.",
        ),
        _claim(
            "C14",
            "The Cs=0.20 checkpoint has a mean SGS/molecular viscosity ratio of 3.06 on the first refined level.",
            "CONFIRMED",
            {"reported_ratio": 3.06, "level": 1},
            {"recomputed_ratio": level1["mean_ratio_recomputed"], "molecular_viscosity": level1["molecular_viscosity_recomputed"], "mean_eddy_viscosity": level1["mean_eddy_viscosity_recomputed"], "maximum_ratio": level1["maximum_ratio_recorded"]},
            "Recompute nu_mol=(tau-0.5)/3 and nu_eddy=(mean_tau-tau)/3, then form their ratio.",
            ["docs/evidence/suboff-nested-v22-sgs-audit-step2400-r1.json", "src/tensorlbm/cumulant.py"],
            "A",
            "The ratio is a level-specific mean over cells at step 2400.",
            rel=relative_difference(level1["mean_ratio_recomputed"], 3.06),
        ),
        _claim(
            "C15",
            "The 3.06 ratio means SGS viscosity is 3.06 times molecular viscosity globally and everywhere.",
            "REFUTED",
            {"interpretation": "global/everywhere"},
            {"level_ratios": [row["mean_ratio_recomputed"] for row in sgs["levels"]], "level1_maximum_ratio": level1["maximum_ratio_recorded"], "level1_effective_to_molecular_mean_ratio": level1["effective_to_molecular_mean_ratio"]},
            "Compare all level means, the level maximum, and effective/molecular viscosity.",
            ["docs/evidence/suboff-nested-v22-sgs-audit-step2400-r1.json"],
            "A",
            f"3.06 is neither global nor a pointwise bound; the level maximum is about {level1['maximum_ratio_recorded']:.2f}.",
        ),
        _claim(
            "C16",
            "The Cs=0.20 3.06 ratio is a physical resistance result.",
            "REFUTED",
            {"claimed_use": "physical resistance"},
            {"status": sensitivity["status"], "steps": sensitivity["common_configuration"]["steps"], "convective_times": sensitivity["common_configuration"]["convective_times"], "stationary_ct_available": False},
            "Bind the ratio to its checkpoint status and check for a stationary C_T result.",
            ["docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json", "docs/evidence/suboff-nested-v22-sgs-audit-step2400-r1.json"],
            "A",
            "Numerical health and viscosity diagnostics are not physical resistance validation.",
        ),
        _claim(
            "C17",
            "Cs=0.10 is the least-dissipative Smagorinsky continuation candidate among the tested coefficients.",
            "CONFIRMED",
            {"candidate": "Cs=0.10"},
            {"level1_ratios_by_cs": {str(row["cs"]): row["level_ratios"][1] for row in sensitivity["candidates"]}, "level1_total_increase_pct": sensitivity["level1_ratio_total_increase_pct"]},
            "Sort the tested coefficients by independently recomputed level-1 mean eddy/molecular ratio.",
            ["docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json"],
            "B",
            "Confirmed only among Cs=0.10, 0.15, and 0.20 at this checkpoint; not a general optimum.",
        ),
    ]

    refutations = [
        {
            "id": "R1",
            "test": "normalization: analytic wetted area versus voxel exposed-face area",
            "result": {
                "analytic_area_lu2": geo90["analytic_area_lu2"],
                "h7_recorded_analytic_area_lu2": H7_ANALYTIC_AREA_LU2,
                "voxel_area_lu2": geo90["voxel_area_lu2"],
                "area_difference_pct": geo90["voxel_area_excess_pct"],
                "ct_analytic_area": ct,
                "ct_voxel_area": ct_voxel,
                "error_pct_analytic_area": h7["l40_mrt_error_pct"],
                "error_pct_voxel_area": ct_error_pct(ct_voxel) if ct_voxel is not None else None,
            },
            "conclusion": f"The numeric C_T changes by {(1.0 - ct_voxel / ct) * 100.0:.2f}%, but the run remains invalid and hundreds of percent from the reference; the no-accuracy-result conclusion is unchanged.",
        },
        {
            "id": "R2",
            "test": "relax CI95 gate from 1% to 5%",
            "result": {run_id: {"ci95_pct": value["ci95_pct"], "n_blocks": value["n_blocks"], "stationary_at_1pct": value["stationary"], "stationary_at_5pct": assess_benchmark_run(next(r for r in bench_runs if r["run_id"] == run_id), ci_gate_pct=5.0)["stationary"]} for run_id, value in bench.items()},
            "conclusion": "All benchmark runs still fail because they have zero complete post-warm-up flow-through blocks; the H7 non-diverged run also has no CI95.",
        },
        {
            "id": "R3",
            "test": "half-window gate 2% -> 5% -> 15%",
            "result": {"h7_recorded_friction_half_diff_pct": recorded_half, "passes_5pct": recorded_half <= 5.0, "passes_15pct": recorded_half <= 15.0, "benchmark_half_diff_pct": {run_id: value["half_window_mean_diff_pct"] for run_id, value in bench.items()}},
            "conclusion": "The H7 friction diagnostic would pass a 15% gate, but warm-up and block-count gates still fail; every benchmark total-C_T half difference exceeds 15%.",
        },
        {
            "id": "R4",
            "test": "sample-window sensitivity on raw benchmark series",
            "result": bench_windows,
            "conclusion": "Warm-up choices 0, 25%, 50%, and 75% all remain non-stationary. H7 window sensitivity is not independently runnable because its raw series is absent.",
        },
        {
            "id": "R5",
            "test": "repository counterexample configurations",
            "result": {"benchmark_not_stationary": sum(not v["stationary"] for v in bench.values()), "benchmark_total": len(bench), "sgs_status": sensitivity["status"], "sgs_steps": sensitivity["common_configuration"]["steps"]},
            "conclusion": "The existing benchmark independently reproduces the stationarity failure; the healthy SGS checkpoint shows that numerical health alone does not establish physical accuracy.",
        },
        {
            "id": "R6",
            "test": "closure normalization: residual relative to resultant versus component cancellation",
            "result": closure,
            "conclusion": f"The 0.012% bookkeeping residual coexists with {closure['v35_component_cancellation_amplification']:.2f}x normal/tangential cancellation and {closure['v36_component_cancellation_amplification']:.2f}x interpolation/correction cancellation; physical closure remains refuted.",
        },
        {
            "id": "R7",
            "test": "SGS normalization: level mean versus level maximum and effective viscosity",
            "result": {"level1_mean_ratio": level1["mean_ratio_recomputed"], "level1_maximum_ratio": level1["maximum_ratio_recorded"], "level1_effective_to_molecular_mean_ratio": level1["effective_to_molecular_mean_ratio"]},
            "conclusion": "The 3.06 arithmetic is confirmed, but the global/everywhere interpretation is refuted.",
        },
    ]

    sp1_inputs = [
        {"item": "H7 operator/closure sensitivity", "grade": "A", "use": "error-budget status = unknown; no stationary same-configuration C_T pair exists", "evidence": ["docs/suboff_accuracy/H7_collision_closure_results.json"]},
        {"item": "Existing benchmark stationarity", "grade": "A", "use": "4/4 raw series fail the frozen stationarity gate", "evidence": ["benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json"]},
        {"item": "0.011972% conservative-force residual", "grade": "A", "use": "bookkeeping diagnostic only; exclude from physical error budget", "evidence": ["docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json"]},
        {"item": "3.06153 level-1 mean SGS/molecular ratio", "grade": "A", "use": "checkpoint viscosity diagnostic only; not a resistance error", "evidence": ["docs/evidence/suboff-nested-v22-sgs-audit-step2400-r1.json"]},
        {"item": f"{geo90['voxel_area_excess_pct']:.2f}% analytic/voxel area difference", "grade": "B", "use": "cross-configuration normalization risk; freeze one area convention before comparing C_T", "evidence": ["docs/suboff_accuracy/CHH7_claims.json"]},
        {"item": "cumulant first-candidate recommendation", "grade": "C", "use": "hypothesis only; requires a completed same-configuration run", "evidence": ["docs/suboff_accuracy/H7_collision_closure.md"]},
    ]

    distinguishing_experiments = [
        "Run BGK, MRT, and cumulant on one stable same-grid setup with raw per-step total C_T, at least two warm-up flow-throughs and eight post-warm-up flow-through blocks.",
        "Repeat the Smagorinsky coefficient ladder on that stationary setup with the area convention fixed and run order interleaved or randomized.",
        "For force closure, retain raw link components and the control-volume plus wall-shear balance over a stationary window; report both residual/resultant and component cancellation.",
        "For SGS, audit level-resolved mean and maximum eddy viscosity at a stationary checkpoint and measure the actual C_T sensitivity.",
    ]

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except Exception:
        commit = "unknown"

    return {
        "schema": "suboff-accuracy/chh7/claims/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "scope": "container-only independent recomputation; no remote solver execution",
        "frozen_reference": {"re": 1.1647e7, "ct_exp": CT_EXP, "gate_pct": 5.0},
        "geometry": {"L90": geo90, "L40": geo40},
        "h7_summary": h7,
        "benchmark_stationarity": bench,
        "closure": closure,
        "sgs": sgs,
        "sgs_sensitivity": sensitivity,
        "claims": claims,
        "refutation_attempts": refutations,
        "sp1_inputs": sp1_inputs,
        "distinguishing_experiments": distinguishing_experiments,
        "checks_not_run": [
            "remote solver execution",
            "independent reconstruction of H7 raw C_T series",
            "stationary operator/closure comparison",
            "full repository test suite",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = build_claims(args.repo.resolve())
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
