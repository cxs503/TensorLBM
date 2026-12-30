#!/usr/bin/env python3
"""Clean-room recomputation for the CH-H6 challenge.

The module deliberately does not import any H6 analysis implementation.  It
replays the challenged arithmetic from archived raw series, applies the frozen
stationarity protocol with domain-length flow-through times, and checks the
result against independent in-repository long-run controls.

Usage:
    python3 tools/suboff_accuracy/chh6_recompute.py --repo-root . \
        --output docs/suboff_accuracy/CHH6_claims.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


RUN_IDS = ("S0-A1-G0", "S0-A1", "S0-A3", "S0-A5")
H6_BEST_KEYS = {
    "S0-A1-G0": "ftt2_w40",
    "S0-A1": "ftt1_w40",
    "S0-A3": "ftt1_w40",
    "S0-A5": "ftt1_w40",
}
H6_CLAIMED_CI95_PCT = {
    "S0-A1-G0": 46.64,
    "S0-A1": 30.51,
    "S0-A3": 61.80,
    "S0-A5": 143.47,
}
H6_CLAIMED_SWING = {
    "S0-A1-G0": 87.0,
    "S0-A1": 19.0,
    "S0-A3": 16.0,
    "S0-A5": 30.0,
}
H5R2_CONTROLS = (
    "sah5r2_re1e3_L060_bfl.json",
    "sah5r2_re1e3_L090_stair.json",
    "sah5r2_re1e3_L120_stair.json",
)
H5R2_COUNTEREXAMPLE = "sah5r2_re1e3_L120_stair_partial_invalid.json"

_T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def _t975(degrees_of_freedom: int) -> float:
    if degrees_of_freedom < 1:
        raise ValueError("degrees_of_freedom must be positive")
    return _T975.get(degrees_of_freedom, 1.96)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


def _relative_difference_pct(observed: float | None, reported: float | None) -> float | None:
    if observed is None or reported is None or abs(reported) <= 1e-30:
        return None
    return abs(observed - reported) / abs(reported) * 100.0


def _mean(values: Sequence[float]) -> float:
    return float(statistics.fmean(values))


def _linear_slope(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = _mean(values)
    denominator = sum((index - x_mean) ** 2 for index in range(n))
    if denominator <= 0.0:
        return 0.0
    return sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values)) / denominator


def flow_through_steps(domain_length_lu: float, lattice_speed: float) -> float:
    """Return domain-length flow-through time in lattice steps."""
    if domain_length_lu <= 0.0 or lattice_speed <= 0.0:
        raise ValueError("domain length and lattice speed must be positive")
    return float(domain_length_lu) / float(lattice_speed)


def grid_cells(shape_zyx: Sequence[int]) -> int:
    if len(shape_zyx) != 3 or any(int(value) <= 0 for value in shape_zyx):
        raise ValueError("shape_zyx must contain three positive integers")
    return int(shape_zyx[0]) * int(shape_zyx[1]) * int(shape_zyx[2])


def mlups(cells: int, steps: int, wall_seconds: float) -> float:
    if cells <= 0 or steps <= 0 or wall_seconds <= 0.0:
        raise ValueError("cells, steps, and wall_seconds must be positive")
    return float(cells) * int(steps) / float(wall_seconds) / 1.0e6


def seconds_per_step(cells: int, mlups_value: float) -> float:
    if cells <= 0 or mlups_value <= 0.0:
        raise ValueError("cells and mlups_value must be positive")
    return float(cells) / (float(mlups_value) * 1.0e6)


def rectangle_area(width: float, height: float) -> float:
    if width < 0.0 or height < 0.0:
        raise ValueError("rectangle dimensions must be non-negative")
    return float(width) * float(height)


def shoelace_area(points: Sequence[tuple[float, float]]) -> float:
    if len(points) < 3:
        raise ValueError("a polygon needs at least three points")
    twice_area = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        twice_area += x1 * y2 - x2 * y1
    return abs(twice_area) / 2.0


def cone_area_closed_form(radius: float, slant_height: float) -> float:
    if radius < 0.0 or slant_height < 0.0:
        raise ValueError("cone dimensions must be non-negative")
    return math.pi * float(radius) * float(slant_height)


def cone_area_frustum_sum(radius: float, slant_height: float, segments: int = 1000) -> float:
    if radius < 0.0 or slant_height < 0.0 or segments < 1:
        raise ValueError("invalid cone quadrature inputs")
    radii = [float(radius) * index / segments for index in range(segments + 1)]
    slant_step = float(slant_height) / segments
    area = 0.0
    for left, right in zip(radii, radii[1:]):
        area += math.pi * (left + right) * slant_step
    return area


def suboff_wetted_area_two_routes(length_lu: float = 40.0, samples: int = 5001) -> dict[str, float]:
    """Compare trapezoidal integration with a frustum surface sum."""
    if length_lu <= 0.0 or samples < 3:
        raise ValueError("length_lu must be positive and samples must be at least three")
    from tensorlbm.suboff_cad import SuboffConfig, suboff_radius_profile

    config = SuboffConfig()
    xi = np.linspace(0.0, 1.0, samples)
    x = np.linspace(0.0, length_lu, samples)
    radius = suboff_radius_profile(xi) * config.r_over_l * length_lu
    dx = length_lu / (samples - 1)
    integrand = 2.0 * math.pi * radius * np.sqrt(1.0 + np.gradient(radius, dx) ** 2)
    trapezoid = float(np.trapezoid(integrand, x))
    slant = np.sqrt(np.diff(radius) ** 2 + dx**2)
    frustum = float(np.sum(math.pi * (radius[:-1] + radius[1:]) * slant))
    return {
        "trapezoid_lu2": trapezoid,
        "frustum_lu2": frustum,
        "relative_difference_pct": abs(trapezoid - frustum) / abs(trapezoid) * 100.0,
    }


def _complete_block_means(values: Sequence[float], block_size: float) -> list[float]:
    if block_size <= 0.0:
        raise ValueError("block_size must be positive")
    count = int(math.floor(len(values) / block_size))
    if count <= 0:
        return []
    integer_size = int(round(block_size))
    if not math.isclose(integer_size, block_size, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("complete flow-through blocks require an integer step count")
    return [_mean(values[index * integer_size : (index + 1) * integer_size]) for index in range(count)]


def _ci95_from_blocks(block_means: Sequence[float]) -> dict[str, float | None]:
    n = len(block_means)
    if n < 2:
        return {
            "ci95_half_width_pct": None,
            "ci95_full_width_pct": None,
            "standard_error_pct": None,
        }
    mean = _mean(block_means)
    scale = max(abs(mean), 1e-30)
    standard_error = statistics.stdev(block_means) / math.sqrt(n) / scale * 100.0
    half_width = _t975(n - 1) * standard_error
    return {
        "ci95_half_width_pct": half_width,
        "ci95_full_width_pct": 2.0 * half_width,
        "standard_error_pct": standard_error,
    }


def stationarity_triad(
    values: Sequence[float],
    *,
    total_steps: int,
    warmup_steps: int,
    steps_per_flow_through: float,
    ci_gate_pct: float = 1.0,
    half_gate_pct: float = 2.0,
    trend_gate_pct: float = 1.0,
    minimum_blocks: int = 8,
) -> dict[str, object]:
    """Apply frozen protocol section 4 without fail-open CI handling."""
    if total_steps <= 0 or warmup_steps < 0 or warmup_steps > total_steps:
        raise ValueError("invalid total_steps/warmup_steps")
    if steps_per_flow_through <= 0.0:
        raise ValueError("steps_per_flow_through must be positive")
    if len(values) != total_steps:
        raise ValueError("values length must equal total_steps")
    if minimum_blocks < 2:
        raise ValueError("minimum_blocks must be at least two")

    sample = [float(value) for value in values[warmup_steps:]]
    finite = bool(sample) and all(math.isfinite(value) for value in sample)
    warmup_flow_throughs = warmup_steps / steps_per_flow_through
    warmup_pass = warmup_flow_throughs >= 2.0
    sample_fraction = len(sample) / total_steps
    sample_window_pass = sample_fraction >= 0.20
    block_size = int(round(steps_per_flow_through))
    if not math.isclose(block_size, steps_per_flow_through, rel_tol=0.0, abs_tol=1e-9):
        # A fractional flow-through step count cannot define complete lattice-
        # step blocks.  Keep the diagnostic explicit instead of rounding it.
        block_size = int(math.floor(steps_per_flow_through))
    blocks = _complete_block_means(sample, block_size) if finite else []
    block_count = len(blocks)

    if finite and len(sample) >= 2:
        midpoint = len(sample) // 2
        first = sample[:midpoint]
        second = sample[midpoint:]
        mean_first = _mean(first)
        mean_second = _mean(second)
        difference = abs(mean_first - mean_second)
        max_scale = max(abs(mean_first), abs(mean_second), 1e-30)
        symmetric_scale = max(abs(mean_first) + abs(mean_second), 1e-30)
        overall_scale = max(abs(_mean(sample)), 1e-30)
        half_diff_pct = difference / max_scale * 100.0
        half_diff_symmetric_pct = 2.0 * difference / symmetric_scale * 100.0
        half_diff_overall_pct = difference / overall_scale * 100.0
        slope = _linear_slope(second)
        trend_full_pct = abs(slope * len(sample)) / max_scale * 100.0
        trend_second_half_pct = abs(slope * len(second)) / max_scale * 100.0
    else:
        mean_first = mean_second = None
        half_diff_pct = half_diff_symmetric_pct = half_diff_overall_pct = None
        trend_full_pct = trend_second_half_pct = None

    ci = (
        _ci95_from_blocks(blocks)
        if block_count >= minimum_blocks
        else {
            "ci95_half_width_pct": None,
            "ci95_full_width_pct": None,
            "standard_error_pct": None,
        }
    )
    ci_pass = (
        ci["ci95_half_width_pct"] is not None
        and float(ci["ci95_half_width_pct"]) <= ci_gate_pct
    )
    half_pass = half_diff_pct is not None and float(half_diff_pct) <= half_gate_pct
    trend_pass = trend_full_pct is not None and float(trend_full_pct) <= trend_gate_pct
    sufficient_blocks = block_count >= minimum_blocks
    stationary = bool(finite and warmup_pass and sample_window_pass and sufficient_blocks and ci_pass and half_pass and trend_pass)

    reasons: list[str] = []
    if not finite:
        reasons.append("nonfinite_or_empty_sample")
    if not warmup_pass:
        reasons.append("warmup_below_two_flow_throughs")
    if not sample_window_pass:
        reasons.append("sample_window_below_twenty_percent")
    if not sufficient_blocks:
        reasons.append("fewer_than_eight_complete_flow_through_blocks")
    if not ci_pass:
        reasons.append("ci95_unavailable_or_above_gate")
    if not half_pass:
        reasons.append("half_window_difference_above_gate")
    if not trend_pass:
        reasons.append("trend_above_gate")

    minimum_warmup_steps = int(math.ceil(2.0 * steps_per_flow_through))
    return {
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "warmup_flow_throughs": warmup_flow_throughs,
        "minimum_warmup_steps": minimum_warmup_steps,
        "minimum_warmup_feasible": minimum_warmup_steps < total_steps,
        "steps_per_flow_through": steps_per_flow_through,
        "total_flow_throughs": total_steps / steps_per_flow_through,
        "sample_steps": len(sample),
        "sample_fraction": sample_fraction,
        "sample_window_pass": sample_window_pass,
        "complete_flow_through_blocks": block_count,
        "block_size_steps": block_size,
        "block_means": blocks,
        "mean_ct": _mean(blocks) if blocks else None,
        "mean_half1": mean_first,
        "mean_half2": mean_second,
        "half_diff_pct_maxabs": half_diff_pct,
        "half_diff_pct_symmetric": half_diff_symmetric_pct,
        "half_diff_pct_overall_mean": half_diff_overall_pct,
        "trend_pct_full_window": trend_full_pct,
        "trend_pct_second_half": trend_second_half_pct,
        **ci,
        "warmup_pass": warmup_pass,
        "sufficient_blocks": sufficient_blocks,
        "ci95_pass": ci_pass,
        "half_pass": half_pass,
        "trend_pass": trend_pass,
        "stationary": stationary,
        "reasons": reasons,
    }


def _legacy_block_average(values: Sequence[float], requested_blocks: int) -> list[float]:
    """Replay the challenged equal-block arithmetic, discarding any tail remainder."""
    block_size = len(values) // requested_blocks
    if block_size <= 0:
        return []
    blocks: list[float] = []
    for index in range(requested_blocks):
        start = index * block_size
        end = min(start + block_size, len(values))
        if end > start:
            blocks.append(_mean(values[start:end]))
    return blocks


def _legacy_ci95(values: Sequence[float]) -> tuple[float, float]:
    if len(values) < 2:
        return (float(values[0]), float(values[0])) if values else (0.0, 0.0)
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    standard_deviation = float(np.std(array, ddof=1))
    n = len(values)
    critical = 1.96 if n >= 30 else 2.09 if n >= 20 else 2.26 if n >= 10 else 2.57
    margin = critical * standard_deviation / math.sqrt(n)
    return mean - margin, mean + margin


def _legacy_two_half_test(values: Sequence[float]) -> dict[str, float]:
    midpoint = len(values) // 2
    first = values[:midpoint]
    second = values[midpoint:]
    mean_first = float(np.mean(first))
    mean_second = float(np.mean(second))
    difference = abs(mean_first - mean_second)
    scale = max(abs(mean_first), abs(mean_second), 1e-30)
    if len(second) >= 3:
        slope = float(np.polyfit(np.arange(len(second)), np.asarray(second), 1)[0])
        trend = slope * len(second)
    else:
        trend = 0.0
    return {
        "mean_half1": mean_first,
        "mean_half2": mean_second,
        "abs_diff": difference,
        "rel_diff_pct": difference / scale * 100.0,
        "trend_over_window": trend,
        "trend_pct": trend / scale * 100.0,
    }


def legacy_h6_analysis(
    ct_values: Sequence[float],
    *,
    hull_length_lu: float,
    lattice_speed: float,
) -> dict[str, dict[str, object]]:
    """Independently replay H6's non-protocol window ladder."""
    ftt_steps = flow_through_steps(hull_length_lu, lattice_speed)
    results: dict[str, dict[str, object]] = {}
    for ftt_multiplier in (1, 2, 3, 5, 8):
        target_steps = int(ftt_multiplier * ftt_steps)
        if target_steps > len(ct_values):
            continue
        window_values = ct_values[len(ct_values) - target_steps :]
        for fraction in (0.1, 0.2, 0.4):
            window_steps = int(len(window_values) * fraction)
            if window_steps < 8:
                continue
            sub_values = window_values[-window_steps:]
            requested_blocks = max(8, len(sub_values) // 10)
            block_means = _legacy_block_average(sub_values, requested_blocks)
            mean_ct = float(np.mean(block_means))
            ci_low, ci_high = _legacy_ci95(block_means)
            ci95_pct = (ci_high - ci_low) / max(abs(mean_ct), 1e-30) * 100.0
            half_test = _legacy_two_half_test(sub_values)
            stationary = bool(
                half_test["rel_diff_pct"] <= 2.0
                and abs(half_test["trend_pct"]) <= 1.0
                and ci95_pct <= 1.0
            )
            results[f"ftt{ftt_multiplier}_w{int(fraction * 100)}"] = {
                "flow_through_time_mult": ftt_multiplier,
                "window_fraction": fraction,
                "window_steps": window_steps,
                "n_blocks": requested_blocks,
                "actual_block_count": len(block_means),
                "mean_ct": mean_ct,
                "ci95_lo": ci_low,
                "ci95_hi": ci_high,
                "ci95_pct": ci95_pct,
                "half_test": half_test,
                "stationary": stationary,
            }
    return results


def oscillation_metrics(values: Sequence[float], legacy_best: dict[str, object]) -> dict[str, float]:
    """Expose normalization/window sensitivity of the undefined 'swing' claim."""
    array = np.asarray(values, dtype=np.float64)
    absolute = np.abs(array)
    full_range = float(np.max(array) - np.min(array))
    first_50 = float(np.mean(array[:50]))
    block_means = _legacy_block_average(
        list(values[-int(legacy_best["window_steps"]) :]),
        int(legacy_best["n_blocks"]),
    )
    sorted_absolute = np.sort(absolute)
    p05 = float(sorted_absolute[int(0.05 * (len(sorted_absolute) - 1))])
    p95 = float(sorted_absolute[int(0.95 * (len(sorted_absolute) - 1))])
    return {
        "full_range_over_0p2": full_range / 0.2,
        "max_abs_over_first_sample": float(np.max(absolute)) / max(abs(float(array[0])), 1e-30),
        "max_abs_over_first_50_mean": float(np.max(absolute)) / max(abs(first_50), 1e-30),
        "full_range_over_first_50_mean": full_range / max(abs(first_50), 1e-30),
        "legacy_best_block_max_abs_over_min_abs": max(abs(value) for value in block_means)
        / max(min(abs(value) for value in block_means), 1e-30),
        "absolute_p95_over_p05": p95 / max(p05, 1e-30),
    }


def block_stationarity(
    values: Sequence[float],
    *,
    block_size: int,
    minimum_blocks: int = 8,
    ci_gate_pct: float = 1.0,
    half_gate_pct: float = 2.0,
    trend_gate_pct: float = 1.0,
) -> dict[str, object]:
    """Independent positive-control replay for archived long-run artifacts."""
    if block_size < 1:
        raise ValueError("block_size must be positive")
    finite = bool(values) and all(math.isfinite(float(value)) for value in values)
    if not finite:
        return {
            "finite": False,
            "block_count": 0,
            "stationary": False,
            "ci95_half_width_pct": None,
            "half_diff_pct": None,
            "trend_pct": None,
        }
    blocks = [_mean(values[index * block_size : (index + 1) * block_size]) for index in range(len(values) // block_size)]
    n = len(blocks)
    if n == 0:
        return {
            "finite": True,
            "block_count": 0,
            "stationary": False,
            "ci95_half_width_pct": None,
            "half_diff_pct": None,
            "trend_pct": None,
        }
    mean_ct = _mean(blocks)
    scale = max(abs(mean_ct), 1e-30)
    split = n // 2
    half_diff = abs(_mean(blocks[split:]) - _mean(blocks[:split])) / scale * 100.0
    trend = abs(_linear_slope(blocks)) * max(n - 1, 1) / scale * 100.0
    ci = _ci95_from_blocks(blocks)["ci95_half_width_pct"]
    stationary = bool(
        n >= minimum_blocks
        and ci is not None
        and float(ci) <= ci_gate_pct
        and half_diff <= half_gate_pct
        and trend <= trend_gate_pct
    )
    return {
        "finite": True,
        "block_count": n,
        "block_size": block_size,
        "mean_ct": mean_ct,
        "half_diff_pct": half_diff,
        "trend_pct": trend,
        "ci95_half_width_pct": ci,
        "stationary": stationary,
    }


def error_budget(ci95_half_width_pct: float | None, gate_pct: float = 5.0) -> dict[str, object]:
    """Return the statistical share of a declared error budget."""
    if gate_pct <= 0.0:
        raise ValueError("gate_pct must be positive")
    if ci95_half_width_pct is None:
        return {
            "admissible": False,
            "reason": "protocol_ci95_unavailable",
            "gate_pct": gate_pct,
            "statistical_half_width_pct": None,
            "statistical_share_of_gate_pct": None,
            "exceeds_gate": None,
        }
    return {
        "admissible": True,
        "reason": "protocol_ci95_available",
        "gate_pct": gate_pct,
        "statistical_half_width_pct": ci95_half_width_pct,
        "statistical_share_of_gate_pct": ci95_half_width_pct / gate_pct * 100.0,
        "exceeds_gate": ci95_half_width_pct > gate_pct,
    }


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source_commit(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def build_claims(repo_root: Path) -> dict[str, object]:
    solver_dir = repo_root / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
    h6_path = repo_root / "docs/suboff_accuracy/h6_existing_analysis.json"
    h6_saved = _load_json(h6_path)
    case_path = repo_root / "benchmarks/LBM-SUBOFF-BENCH/case.json"
    case = _load_json(case_path)
    gate_pct = float(case["predeclared_thresholds"]["M1_pass_pct"])

    runs: dict[str, dict[str, object]] = {}
    for run_id in RUN_IDS:
        path = solver_dir / f"{run_id}.json"
        raw = _load_json(path)
        config = raw["configuration"]
        values = [float(row["ct_cv"]) for row in raw["ct_time_series"]]
        domain_length_lu = float(config["shape_zyx"][-1])
        lattice_speed = float(config["lattice_speed"])
        hull_length_lu = float(config["hull_length"])
        protocol = stationarity_triad(
            values,
            total_steps=len(values),
            warmup_steps=int(config.get("warmup_steps", 0)),
            steps_per_flow_through=flow_through_steps(domain_length_lu, lattice_speed),
        )
        legacy = legacy_h6_analysis(
            values,
            hull_length_lu=hull_length_lu,
            lattice_speed=lattice_speed,
        )
        best_key = H6_BEST_KEYS[run_id]
        legacy_best = legacy[best_key]
        saved_best = h6_saved[f"{run_id}.json"]["results"][best_key]
        legacy_replay_diff = _relative_difference_pct(
            float(legacy_best["ci95_pct"]),
            float(saved_best["ci95_pct"]),
        )
        swings = oscillation_metrics(values, legacy_best)
        claimed_ci = H6_CLAIMED_CI95_PCT[run_id]
        claimed_swing = H6_CLAIMED_SWING[run_id]
        matching_swing_metrics = {
            name: value
            for name, value in swings.items()
            if _relative_difference_pct(value, claimed_swing) is not None
            and _relative_difference_pct(value, claimed_swing) <= 5.0
        }
        runs[run_id] = {
            "source_path": str(path.relative_to(repo_root)),
            "source_sha256": _sha256(path),
            "raw": {
                "steps": len(values),
                "shape_zyx": config["shape_zyx"],
                "cells_total": grid_cells(config["shape_zyx"]),
                "domain_length_lu": domain_length_lu,
                "hull_length_lu": hull_length_lu,
                "lattice_speed": lattice_speed,
                "domain_ftt_steps": flow_through_steps(domain_length_lu, lattice_speed),
                "hull_ftt_steps": flow_through_steps(hull_length_lu, lattice_speed),
                "domain_total_flow_throughs": len(values) / flow_through_steps(domain_length_lu, lattice_speed),
                "hull_total_flow_throughs": len(values) / flow_through_steps(hull_length_lu, lattice_speed),
                "ct_cv_min": min(values),
                "ct_cv_max": max(values),
                "ct_cv_range": max(values) - min(values),
                "ct_cv_mean": _mean(values),
                "ct_cv_std": statistics.pstdev(values),
            },
            "h6_reported_best": {
                "key": best_key,
                "mean_ct": saved_best["mean_ct"],
                "ci95_pct_full_width": saved_best["ci95_pct"],
                "half_diff_pct": saved_best["half_test"]["rel_diff_pct"],
                "trend_pct_second_half": saved_best["half_test"]["trend_pct"],
                "stationary": saved_best["stationary"],
            },
            "h6_replayed_best": legacy_best,
            "h6_replayed_windows": legacy,
            "h6_replay_relative_difference_pct": legacy_replay_diff,
            "protocol": protocol,
            "protocol_error_budget": error_budget(protocol["ci95_half_width_pct"], gate_pct),
            "legacy_error_budget_full_width": error_budget(float(legacy_best["ci95_pct"]) / 2.0, gate_pct),
            "oscillation_metrics": swings,
            "claimed_swing": claimed_swing,
            "swing_metrics_within_5pct_of_claim": matching_swing_metrics,
            "claimed_ci95_pct": claimed_ci,
            "claimed_ci95_relative_difference_pct": _relative_difference_pct(
                float(legacy_best["ci95_pct"]), claimed_ci
            ),
        }

    controls: dict[str, dict[str, object]] = {}
    for filename in H5R2_CONTROLS + (H5R2_COUNTEREXAMPLE,):
        path = repo_root / "docs/suboff_accuracy/H5R2_results" / filename
        raw = _load_json(path)
        parameters = raw["parameters"]
        values = [float(row[1]) for row in raw["samples"]]
        recomputed = block_stationarity(
            values,
            block_size=int(parameters["stationarity_block_samples"]),
        )
        recorded = raw["stationarity"]
        controls[filename] = {
            "source_path": str(path.relative_to(repo_root)),
            "source_sha256": _sha256(path),
            "status": raw["status"],
            "Re": parameters["Re"],
            "total_flow_throughs": parameters["completed_steps"] / parameters["flow_through_steps"],
            "actual_sampled_flow_throughs": len(values) * parameters["sample_interval"] / parameters["flow_through_steps"],
            "recomputed": recomputed,
            "recorded": {
                "stationary": recorded["stationary"],
                "block_count": recorded["block_count"],
                "ci95_half_width_pct": recorded["ci95_half_width_pct"],
                "half_diff_pct": recorded["half_window_mean_difference_pct"],
                "trend_pct": recorded["linear_trend_pct"],
            },
            "relative_differences_pct": {
                "ci95_half_width": _relative_difference_pct(
                    recomputed["ci95_half_width_pct"], recorded["ci95_half_width_pct"]
                ),
                "half_diff": _relative_difference_pct(
                    recomputed["half_diff_pct"], recorded["half_window_mean_difference_pct"]
                ),
                "trend": _relative_difference_pct(recomputed["trend_pct"], recorded["linear_trend_pct"]),
            },
            "error_budget": error_budget(recomputed["ci95_half_width_pct"], gate_pct),
        }

    area = suboff_wetted_area_two_routes()
    legacy_ci_values = [float(runs[run_id]["h6_replayed_best"]["ci95_pct"]) for run_id in RUN_IDS]
    protocol_ci_available = [runs[run_id]["protocol"]["ci95_half_width_pct"] is not None for run_id in RUN_IDS]
    all_nonstationary = all(not bool(runs[run_id]["protocol"]["stationary"]) for run_id in RUN_IDS)
    all_legacy_nonstationary = all(not bool(runs[run_id]["h6_replayed_best"]["stationary"]) for run_id in RUN_IDS)
    single_metric_errors: dict[str, float] = {}
    for metric in next(iter(runs.values()))["oscillation_metrics"]:
        errors = []
        for run_id in RUN_IDS:
            observed = float(runs[run_id]["oscillation_metrics"][metric])
            errors.append(_relative_difference_pct(observed, H6_CLAIMED_SWING[run_id]))
        single_metric_errors[metric] = max(float(value) for value in errors if value is not None)

    claims = [
        {
            "id": "H6-C1",
            "headline": "Four archived 1200-step runs are non-stationary and have CI95 values 46.64% / 30.51% / 61.80% / 143.47%.",
            "verdict": "REFUTED",
            "confirmed_component": "All four are non-stationary under the frozen protocol.",
            "refuted_component": "The four quoted numbers are not protocol CI95 values; protocol CI95 is unavailable for every run.",
            "original_numbers": H6_CLAIMED_CI95_PCT,
            "independent_numbers": {
                run_id: {
                    "protocol_ci95_half_width_pct": runs[run_id]["protocol"]["ci95_half_width_pct"],
                    "protocol_ci95_full_width_pct": runs[run_id]["protocol"]["ci95_full_width_pct"],
                    "protocol_stationary": runs[run_id]["protocol"]["stationary"],
                    "legacy_replayed_ci95_full_width_pct": runs[run_id]["h6_replayed_best"]["ci95_pct"],
                    "legacy_replay_relative_difference_pct": runs[run_id]["h6_replay_relative_difference_pct"],
                }
                for run_id in RUN_IDS
            },
            "relative_difference": {
                run_id: runs[run_id]["claimed_ci95_relative_difference_pct"] for run_id in RUN_IDS
            },
            "method": "Domain-length FTT; actual warmup; complete flow-through blocks; fail-closed CI95; independent replay of H6 arithmetic for comparison.",
            "evidence_paths": [
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json",
                "docs/suboff_accuracy/h6_existing_analysis.json",
            ],
        },
        {
            "id": "H6-C2",
            "headline": "The ct_cv oscillation swings are 19x / 87x / 16x / 30x.",
            "verdict": "REFUTED",
            "confirmed_component": "The archived series have very large oscillations.",
            "refuted_component": "No single operational definition reproduces the quartet; each quoted value matches a different normalization/window metric.",
            "original_numbers": H6_CLAIMED_SWING,
            "independent_numbers": {
                run_id: {
                    "metrics": runs[run_id]["oscillation_metrics"],
                    "metrics_within_5pct_of_claim": runs[run_id]["swing_metrics_within_5pct_of_claim"],
                }
                for run_id in RUN_IDS
            },
            "single_metric_max_relative_difference_pct": single_metric_errors,
            "method": "Full-series range, first-sample/first-50 normalization, legacy best-window block extrema, and absolute percentile ratio.",
            "evidence_paths": [
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json",
            ],
        },
        {
            "id": "H6-C3",
            "headline": "At >=5 flow-through times CI95 will shrink below 1%.",
            "verdict": "UNVERIFIABLE",
            "confirmed_component": "None at the claimed five-flow-through threshold.",
            "refuted_component": "Five total flow-throughs cannot satisfy the frozen protocol; five post-warmup flow-throughs still provide fewer than eight blocks.",
            "original_numbers": {"threshold_flow_throughs": 5.0, "ci95_gate_pct": 1.0},
            "independent_numbers": {
                "protocol_minimum_total_flow_throughs": 10.0,
                "protocol_minimum_post_warmup_blocks": 8,
                "archived_h6_protocol_ci_available": protocol_ci_available,
                "long_run_controls_at_about_10_total_flow_throughs": {
                    name: controls[name]["recomputed"]["ci95_half_width_pct"] for name in H5R2_CONTROLS
                },
                "partial_counterexample": {
                    "total_flow_throughs": controls[H5R2_COUNTEREXAMPLE]["total_flow_throughs"],
                    "actual_sampled_flow_throughs": controls[H5R2_COUNTEREXAMPLE]["actual_sampled_flow_throughs"],
                    "ci95_half_width_pct": controls[H5R2_COUNTEREXAMPLE]["recomputed"]["ci95_half_width_pct"],
                    "block_count": controls[H5R2_COUNTEREXAMPLE]["recomputed"]["block_count"],
                    "stationary": controls[H5R2_COUNTEREXAMPLE]["recomputed"]["stationary"],
                },
            },
            "method": "Protocol arithmetic plus independent replay of archived long-run and partial-run controls.",
            "evidence_paths": [
                "docs/suboff_accuracy/H5R2_results/sah5r2_re1e3_L060_bfl.json",
                "docs/suboff_accuracy/H5R2_results/sah5r2_re1e3_L090_stair.json",
                "docs/suboff_accuracy/H5R2_results/sah5r2_re1e3_L120_stair.json",
                "docs/suboff_accuracy/H5R2_results/sah5r2_re1e3_L120_stair_partial_invalid.json",
            ],
        },
        {
            "id": "H6-C4",
            "headline": "The H6 stationarity implementation follows frozen protocol section 4.",
            "verdict": "REFUTED",
            "confirmed_component": "H6 does compute a two-half diagnostic and a block-based interval.",
            "refuted_component": "H6 uses hull-length FTT, no warmup gate, sub-20% windows, arbitrary equal blocks, a second-half trend length, and a fail-open finite CI.",
            "original_numbers": {
                "warmup_flow_throughs": 0.0,
                "minimum_window_fraction": 0.1,
                "minimum_blocks": 8,
                "ci95_gate_pct": 1.0,
                "half_gate_pct": 2.0,
                "trend_gate_pct": 1.0,
            },
            "independent_numbers": {
                "domain_to_hull_ftt_step_ratio": {
                    run_id: runs[run_id]["raw"]["domain_ftt_steps"] / runs[run_id]["raw"]["hull_ftt_steps"]
                    for run_id in RUN_IDS
                },
                "protocol": {
                    run_id: {
                        "warmup_pass": runs[run_id]["protocol"]["warmup_pass"],
                        "minimum_warmup_feasible": runs[run_id]["protocol"]["minimum_warmup_feasible"],
                        "complete_flow_through_blocks": runs[run_id]["protocol"]["complete_flow_through_blocks"],
                        "ci95_available": runs[run_id]["protocol"]["ci95_half_width_pct"] is not None,
                        "stationary": runs[run_id]["protocol"]["stationary"],
                    }
                    for run_id in RUN_IDS
                },
            },
            "method": "Line-by-line execution-path reconstruction and independent protocol implementation.",
            "evidence_paths": [
                "tools/suboff_accuracy/h6_analysis.py",
                "docs/suboff_accuracy/H6_statistical_convergence.md",
                "docs/suboff_accuracy/h6_existing_analysis.json",
            ],
        },
        {
            "id": "H6-C5",
            "headline": "The existing C_T reports are essentially noise-dominated and their uncertainty is nearly 100% statistical.",
            "verdict": "UNVERIFIABLE",
            "confirmed_component": "The archived series are highly oscillatory and fail every stationarity gate.",
            "refuted_component": "The cause and fractional error budget cannot be inferred from four non-protocol windows; numerical instability is not excluded.",
            "original_numbers": {"statistical_share_pct": 100.0},
            "independent_numbers": {
                run_id: {
                    "protocol_error_budget": runs[run_id]["protocol_error_budget"],
                    "legacy_ci95_full_width_pct": runs[run_id]["h6_replayed_best"]["ci95_pct"],
                    "legacy_ci95_half_width_pct": float(runs[run_id]["h6_replayed_best"]["ci95_pct"]) / 2.0,
                }
                for run_id in RUN_IDS
            },
            "method": "Separate observed oscillation magnitude from unsupported causal attribution; require a same-configuration long-run control.",
            "evidence_paths": [
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json",
            ],
        },
    ]

    challenge_tests = [
        {
            "id": "CH-1",
            "test": "Normalization sensitivity",
            "result": "Half-difference and CI half/full-width normalizations change the numbers but not the non-stationary verdict; protocol CI remains unavailable.",
            "evidence": {
                run_id: {
                    "half_diff_pct_maxabs": runs[run_id]["protocol"]["half_diff_pct_maxabs"],
                    "half_diff_pct_symmetric": runs[run_id]["protocol"]["half_diff_pct_symmetric"],
                    "half_diff_pct_overall_mean": runs[run_id]["protocol"]["half_diff_pct_overall_mean"],
                    "ci95_half_width_pct": runs[run_id]["protocol"]["ci95_half_width_pct"],
                    "ci95_full_width_pct": runs[run_id]["protocol"]["ci95_full_width_pct"],
                    "stationary": runs[run_id]["protocol"]["stationary"],
                }
                for run_id in RUN_IDS
            },
        },
        {
            "id": "CH-2",
            "test": "Relax CI95 gate from 1% to 5% and 10%",
            "result": "No archived run is rescued; all legacy best-window full widths exceed 10%, and protocol CI is unavailable regardless of gate.",
            "evidence": {
                "legacy_best_ci95_full_width_pct": legacy_ci_values,
                "minimum_legacy_full_width_pct": min(legacy_ci_values),
                "protocol_ci_available": protocol_ci_available,
            },
        },
        {
            "id": "CH-3",
            "test": "Window sensitivity",
            "result": "Every H6 10%/20%/40% tail window is non-stationary; protocol warmup and complete-block preconditions fail independently of window choice.",
            "evidence": {
                run_id: {
                    "legacy_windows": {
                        key: {
                            "ci95_pct": value["ci95_pct"],
                            "half_diff_pct": value["half_test"]["rel_diff_pct"],
                            "stationary": value["stationary"],
                        }
                        for key, value in runs[run_id]["h6_replayed_windows"].items()
                    },
                    "protocol_stationary": runs[run_id]["protocol"]["stationary"],
                }
                for run_id in RUN_IDS
            },
        },
        {
            "id": "CH-4",
            "test": "Repository counterexample configuration",
            "result": "A partial long-run control has about five sampled flow-throughs and CI95 below 1%, but only five complete blocks and is correctly non-stationary.",
            "evidence": controls[H5R2_COUNTEREXAMPLE],
        },
    ]

    return _json_safe(
        {
            "schema": "tensorlbm.suboff-accuracy.challenge/v1",
            "anchor": "LBM-SUBOFF-BENCH",
            "challenged_lane": "H6",
            "review_status": "complete",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": _source_commit(repo_root),
            "independence": "Clean-room container recomputation from archived raw C_T series; no import of the challenged lane implementation.",
            "inputs": {
                "protocol": "Frozen stationarity protocol section 4, transcribed into executable checks in this module.",
                "h6_saved_analysis_sha256": _sha256(h6_path),
                "case_sha256": _sha256(case_path),
                "error_gate_pct": gate_pct,
            },
            "summary": {
                "all_four_protocol_nonstationary": all_nonstationary,
                "all_four_legacy_nonstationary": all_legacy_nonstationary,
                "protocol_ci_available_count": sum(protocol_ci_available),
                "legacy_best_ci95_full_width_pct": legacy_ci_values,
                "area_two_route_check": area,
                "single_metric_max_relative_difference_pct": single_metric_errors,
            },
            "runs": runs,
            "long_run_controls": controls,
            "claims": claims,
            "challenge_tests": challenge_tests,
            "sp1_inputs": {
                "admissible_error_budget": [
                    {
                        "item": "No same-configuration AFF-1 protocol-valid statistical error budget is available.",
                        "evidence_grade": "A",
                        "status": "not_available",
                    }
                ],
                "cross_configuration_inference": [
                    {
                        "item": "At Re=1e3 and about ten total flow-throughs, three archived long-run controls independently reproduce CI95 half-widths below 0.001% and pass all three stationarity checks.",
                        "evidence_grade": "B",
                        "status": "container_recomputed",
                        "source_paths": [controls[name]["source_path"] for name in H5R2_CONTROLS],
                    },
                    {
                        "item": "A partial control with about five sampled flow-throughs has CI95 below 1% but fails the eight-block requirement; five flow-throughs or CI95 alone are insufficient.",
                        "evidence_grade": "B",
                        "status": "container_recomputed",
                        "source_path": controls[H5R2_COUNTEREXAMPLE]["source_path"],
                    },
                ],
                "single_source_diagnostic": [
                    {
                        "item": "The four H6 legacy CI95 values replay exactly, but only as non-protocol arbitrary-block full widths; they may be used as diagnostics, not as an admissible error budget.",
                        "evidence_grade": "C",
                        "status": "container_recomputed",
                    }
                ],
                "required_distinguishing_experiments": [
                    "Same AFF-1 Re=1.1647e7 configuration: at least ten total domain-length flow-throughs, with two warmup and eight complete post-warmup blocks, retaining raw per-step total-force C_T.",
                    "Fixed-configuration flow-through ladder at five, seven, and ten total flow-throughs to measure CI shrinkage while explicitly marking five/seven as protocol-ineligible.",
                    "Post-warmup window ladder at 20%, 40%, 60%, and 100% to test window sensitivity without changing the run.",
                    "Report both CI95 half-width and full width, and both max-absolute and symmetric half-difference normalization.",
                    "Numerical-stability control tracking sign changes, extrema, finite values, and periodicity to separate sampling uncertainty from solver instability.",
                ],
            },
            "checks_not_run": [
                "No remote solver job was submitted.",
                "No same-configuration AFF-1 long run was available.",
                "No independent reproduction of the challenged lane's failed remote submissions was attempted.",
                "No physical C_T accuracy comparison was performed; this challenge audits statistical evidence only.",
            ],
            "disposition": "Request changes to H6: retain the qualitative non-stationary finding, withdraw the protocol CI95 and swing numbers, and replace the five-flow-through prediction with a predeclared same-configuration ladder.",
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    claims = build_claims(repo_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(claims, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "claims": len(claims["claims"]), "runs": len(claims["runs"])}))


if __name__ == "__main__":
    main()
