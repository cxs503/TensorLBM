"""Independent recomputation utilities for the CH-H5 challenge.

This module deliberately does not import any H5-r2 analysis module.  It reads
raw force samples and recomputes the protocol stationarity triple, paired
geometry differences, and alternative fits from first principles.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


_T975 = (
    math.inf,
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
)


def _student_t_975(degrees_of_freedom: int) -> float:
    if degrees_of_freedom < 1:
        return math.inf
    if degrees_of_freedom < len(_T975):
        return _T975[degrees_of_freedom]
    return 1.96


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def assess_stationarity(
    samples: Sequence[float],
    *,
    block_size: int,
    minimum_blocks: int = 8,
    half_window_limit_pct: float = 2.0,
    linear_trend_limit_pct: float = 1.0,
    ci95_limit_pct: float = 1.0,
) -> dict:
    """Recompute the frozen three-part stationarity test.

    The confidence interval is a Student-t interval for the mean of complete,
    non-overlapping flow-through block means.  Incomplete trailing samples do
    not enter the block statistics, but they do enter the reported force mean.
    """

    if block_size < 1:
        raise ValueError("block_size must be positive")
    if minimum_blocks < 2:
        raise ValueError("minimum_blocks must be at least two")
    values = tuple(float(value) for value in samples)
    finite = bool(values) and all(math.isfinite(value) for value in values)
    block_count = len(values) // block_size
    if not finite:
        return {
            "finite": False,
            "sample_count": len(values),
            "block_size": block_size,
            "block_count": block_count,
            "block_means": [],
            "mean": None,
            "half_window_mean_difference_pct": None,
            "linear_trend_pct": None,
            "ci95_half_width_pct": None,
            "sufficiently_sampled": False,
            "stationary": False,
            "criteria": {
                "finite": False,
                "minimum_blocks": False,
                "half_window": False,
                "linear_trend": False,
                "ci95": False,
            },
        }

    blocks = [
        float(np.mean(values[index * block_size : (index + 1) * block_size]))
        for index in range(block_count)
    ]
    if not blocks:
        return {
            "finite": True,
            "sample_count": len(values),
            "block_size": block_size,
            "block_count": 0,
            "block_means": [],
            "mean": None,
            "half_window_mean_difference_pct": None,
            "linear_trend_pct": None,
            "ci95_half_width_pct": None,
            "sufficiently_sampled": False,
            "stationary": False,
            "criteria": {
                "finite": True,
                "minimum_blocks": False,
                "half_window": False,
                "linear_trend": False,
                "ci95": False,
            },
        }

    block_mean = float(np.mean(blocks))
    scale = max(abs(block_mean), 1.0e-30)
    if len(blocks) >= 2:
        split = len(blocks) // 2
        early = float(np.mean(blocks[:split]))
        late = float(np.mean(blocks[split:]))
        half_drift = abs(late - early) / scale * 100.0
        x = np.arange(len(blocks), dtype=np.float64)
        x_centered = x - x.mean()
        denominator = float(np.dot(x_centered, x_centered))
        slope = (
            float(np.dot(x_centered, np.asarray(blocks) - block_mean) / denominator)
            if denominator > 0.0
            else math.inf
        )
        trend = abs(slope) * max(len(blocks) - 1, 1) / scale * 100.0
        variance = float(np.var(blocks, ddof=1))
        standard_error_pct = math.sqrt(variance / len(blocks)) / scale * 100.0
        ci95 = _student_t_975(len(blocks) - 1) * standard_error_pct
    else:
        half_drift = math.inf
        trend = math.inf
        ci95 = math.inf

    sufficiently_sampled = len(blocks) >= minimum_blocks
    criteria = {
        "finite": True,
        "minimum_blocks": sufficiently_sampled,
        "half_window": bool(half_drift <= half_window_limit_pct),
        "linear_trend": bool(trend <= linear_trend_limit_pct),
        "ci95": bool(ci95 <= ci95_limit_pct),
    }
    return {
        "finite": True,
        "sample_count": len(values),
        "block_size": block_size,
        "block_count": len(blocks),
        "block_means": blocks,
        "mean": block_mean,
        "half_window_mean_difference_pct": half_drift,
        "linear_trend_pct": trend,
        "ci95_half_width_pct": ci95,
        "sufficiently_sampled": sufficiently_sampled,
        "stationary": bool(all(criteria.values())),
        "criteria": criteria,
        "limits_pct": {
            "half_window": half_window_limit_pct,
            "linear_trend": linear_trend_limit_pct,
            "ci95": ci95_limit_pct,
        },
    }


def validate_sampling_contract(run: dict) -> dict:
    parameters = run.get("parameters", {})
    warmup = _finite_number(parameters.get("warmup_flowthroughs"))
    sample_steps = _finite_number(parameters.get("sample_steps"))
    requested_steps = _finite_number(parameters.get("requested_steps"))
    sample_fraction = (
        sample_steps / requested_steps
        if sample_steps is not None and requested_steps not in (None, 0.0)
        else None
    )
    return {
        "warmup_flowthroughs": warmup,
        "warmup_at_least_2": bool(warmup is not None and warmup >= 2.0),
        "sample_steps": sample_steps,
        "requested_steps": requested_steps,
        "sample_fraction": sample_fraction,
        "sample_at_least_20pct": bool(sample_fraction is not None and sample_fraction >= 0.2),
    }


def recompute_run(path: Path, *, relaxed_gates: bool = False) -> dict:
    run = json.loads(path.read_text(encoding="utf-8"))
    parameters = run.get("parameters", {})
    samples = run.get("samples", [])
    ct_values = [float(row[1]) if row[1] is not None else math.nan for row in samples]
    block_size = parameters.get("stationarity_block_samples")
    if block_size is None:
        block_size = run.get("stationarity", {}).get("block_size")
    if block_size is None:
        raise ValueError(f"missing stationarity block size in {path.name}")
    stationarity = assess_stationarity(
        ct_values,
        block_size=int(block_size),
        half_window_limit_pct=5.0 if relaxed_gates else 2.0,
        ci95_limit_pct=5.0 if relaxed_gates else 1.0,
    )
    sample_mean = float(np.mean(ct_values)) if ct_values and all(math.isfinite(v) for v in ct_values) else None
    sample_std = float(np.std(ct_values, ddof=1)) if sample_mean is not None and len(ct_values) > 1 else None
    denominator = _finite_number(run.get("force", {}).get("normalization_denominator"))
    normalization_errors = []
    if denominator not in (None, 0.0):
        for row in samples:
            ct = _finite_number(row[1])
            force = _finite_number(row[2])
            if ct is not None and force is not None:
                normalization_errors.append(abs(force / denominator - ct))
    reported = run.get("force", {})
    reported_ct = _finite_number(reported.get("C_T"))
    reported_stationarity = run.get("stationarity", {})
    comparisons = {}
    for key, value in (
        ("C_T", sample_mean),
        ("half_window_mean_difference_pct", stationarity["half_window_mean_difference_pct"]),
        ("linear_trend_pct", stationarity["linear_trend_pct"]),
        ("ci95_half_width_pct", stationarity["ci95_half_width_pct"]),
    ):
        original = _finite_number(reported.get(key)) if key == "C_T" else _finite_number(reported_stationarity.get(key))
        if original is None or value is None:
            comparisons[key] = {"reported": original, "recomputed": value, "absolute_difference": None, "relative_difference": None}
        else:
            difference = value - original
            comparisons[key] = {
                "reported": original,
                "recomputed": value,
                "absolute_difference": difference,
                "relative_difference": difference / original if original != 0.0 else None,
            }
    return {
        "file": path.name,
        "run_id": run.get("run_id"),
        "parameters": {
            "Re": parameters.get("Re"),
            "Ma": parameters.get("Ma"),
            "L": parameters.get("L_lat"),
            "wall_treatment": parameters.get("wall_treatment"),
            "backend": parameters.get("backend"),
            "half_domain_symmetry": parameters.get("half_domain_symmetry"),
            "completed_steps": parameters.get("completed_steps"),
            "requested_steps": parameters.get("requested_steps"),
        },
        "C_T": sample_mean,
        "C_T_sample_std": sample_std,
        "C_T_reported": reported_ct,
        "C_T_relative_difference": (
            (sample_mean - reported_ct) / reported_ct
            if sample_mean is not None and reported_ct not in (None, 0.0)
            else None
        ),
        "stationarity": stationarity,
        "stationarity_reported": {
            "stationary": reported_stationarity.get("stationary"),
            "half_window_mean_difference_pct": reported_stationarity.get("half_window_mean_difference_pct"),
            "linear_trend_pct": reported_stationarity.get("linear_trend_pct"),
            "ci95_half_width_pct": reported_stationarity.get("ci95_half_width_pct"),
            "block_count": reported_stationarity.get("block_count"),
        },
        "comparisons": comparisons,
        "sampling_contract": validate_sampling_contract(run),
        "normalization_max_abs_error": max(normalization_errors) if normalization_errors else None,
        "geometry": run.get("geometry", {}),
        "status": run.get("status"),
        "termination_reason": run.get("termination_reason"),
        "source_commit": run.get("source_commit"),
        "runner_sha256": run.get("runner_sha256"),
    }


def paired_delta(ct_stair: float, ct_bfl: float) -> dict:
    if ct_bfl == 0.0:
        raise ValueError("BFL C_T must be nonzero")
    signed = (ct_stair - ct_bfl) / ct_bfl
    return {
        "C_T_stair": ct_stair,
        "C_T_BFL": ct_bfl,
        "delta_abs": abs(ct_stair - ct_bfl) / abs(ct_bfl),
        "delta_rel": abs(ct_stair - ct_bfl) / abs(ct_bfl),
        "delta_signed_rel": signed,
    }


def _ols(x: Sequence[float], y: Sequence[float]) -> dict:
    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)
    if len(x_array) != len(y_array) or len(x_array) < 2:
        raise ValueError("OLS requires at least two paired observations")
    design = np.column_stack((np.ones_like(x_array), x_array))
    intercept, slope = np.linalg.lstsq(design, y_array, rcond=None)[0]
    fitted = intercept + slope * x_array
    residual = y_array - fitted
    sse = float(np.dot(residual, residual))
    sst = float(np.dot(y_array - y_array.mean(), y_array - y_array.mean()))
    r_squared = 1.0 - sse / sst if sst > 0.0 else None
    return {
        "intercept": float(intercept),
        "slope": float(slope),
        "fitted": fitted.tolist(),
        "residuals": residual.tolist(),
        "sse": sse,
        "r_squared": r_squared,
    }


def fit_loglog(points: Iterable[dict]) -> dict:
    rows = list(points)
    lengths = np.asarray([row["L"] for row in rows], dtype=np.float64)
    deltas = np.asarray([row["delta_rel"] for row in rows], dtype=np.float64)
    if len(rows) < 2 or np.any(lengths <= 0.0) or np.any(deltas <= 0.0):
        raise ValueError("log-log fit requires >=2 positive L and delta values")
    x = np.log(lengths)
    y = np.log(deltas)
    fit = _ols(x, y)
    n = len(rows)
    slope_se = None
    slope_ci95 = None
    if n > 2:
        x_centered = x - x.mean()
        sxx = float(np.dot(x_centered, x_centered))
        slope_se = math.sqrt(fit["sse"] / (n - 2) / sxx)
        half_width = _student_t_975(n - 2) * slope_se
        slope_ci95 = [fit["slope"] - half_width, fit["slope"] + half_width]
    critical_l = (
        math.exp((math.log(0.02) - fit["intercept"]) / fit["slope"])
        if fit["slope"] < 0.0
        else None
    )
    leave_one_out = []
    for omitted in range(n):
        keep = [index for index in range(n) if index != omitted]
        subfit = _ols(x[keep], y[keep])
        subcritical = (
            math.exp((math.log(0.02) - subfit["intercept"]) / subfit["slope"])
            if subfit["slope"] < 0.0
            else None
        )
        leave_one_out.append(
            {
                "omitted_L": float(lengths[omitted]),
                "slope": subfit["slope"],
                "intercept": subfit["intercept"],
                "r_squared": subfit["r_squared"],
                "critical_L_at_2pct": subcritical,
            }
        )
    slopes = [item["slope"] for item in leave_one_out]
    criticals = [item["critical_L_at_2pct"] for item in leave_one_out if item["critical_L_at_2pct"] is not None]
    return {
        "model": "log(delta) = intercept + slope * log(L)",
        "n": n,
        "slope": fit["slope"],
        "intercept": fit["intercept"],
        "r_squared": fit["r_squared"],
        "residuals_log": fit["residuals"],
        "residuals_relative_pct": [
            float(deltas[index] / math.exp(fit["fitted"][index]) - 1.0) * 100.0
            for index in range(n)
        ],
        "slope_standard_error": slope_se,
        "slope_ci95": slope_ci95,
        "critical_L_at_2pct": critical_l,
        "leave_one_out": leave_one_out,
        "leave_one_out_slope_interval": [min(slopes), max(slopes)],
        "leave_one_out_critical_L_interval": [min(criticals), max(criticals)] if criticals else None,
        "leave_one_out_finite_critical_count": len(criticals),
    }


def fit_linear_delta(points: Iterable[dict]) -> dict:
    rows = list(points)
    lengths = np.asarray([row["L"] for row in rows], dtype=np.float64)
    deltas = np.asarray([row["delta_rel"] for row in rows], dtype=np.float64)
    fit = _ols(lengths, deltas)
    critical_l = (0.02 - fit["intercept"]) / fit["slope"] if fit["slope"] < 0.0 else None
    if critical_l is not None and critical_l <= 0.0:
        critical_l = None
    return {
        "model": "delta = intercept + slope * L",
        "n": len(rows),
        "intercept": fit["intercept"],
        "slope": fit["slope"],
        "r_squared": fit["r_squared"],
        "residuals": fit["residuals"],
        "critical_L_at_2pct": critical_l,
    }


def fit_intercept_power(points: Iterable[dict]) -> dict:
    """Fit delta = a + b * (L/L0)^p by deterministic profile search."""

    rows = list(points)
    lengths = np.asarray([row["L"] for row in rows], dtype=np.float64)
    deltas = np.asarray([row["delta_rel"] for row in rows], dtype=np.float64)
    if len(rows) < 3:
        raise ValueError("intercept power fit requires at least three points")
    scale = float(np.exp(np.mean(np.log(lengths))))
    x = lengths / scale

    def solve(p: float) -> tuple[float, float, float, float]:
        basis = np.power(x, p)
        design = np.column_stack((np.ones_like(x), basis))
        a, b = np.linalg.lstsq(design, deltas, rcond=None)[0]
        residual = deltas - (a + b * basis)
        return float(a), float(b), float(np.dot(residual, residual)), float(np.dot(deltas - deltas.mean(), deltas - deltas.mean()))

    candidates = np.linspace(-10.0, 10.0, 2001)
    trials = [solve(float(p)) for p in candidates]
    best_index = min(range(len(trials)), key=lambda index: trials[index][2])
    center = float(candidates[best_index])
    refined = np.linspace(center - 0.01, center + 0.01, 1001)
    refined_trials = [solve(float(p)) for p in refined]
    best_refined = min(range(len(refined_trials)), key=lambda index: refined_trials[index][2])
    p = float(refined[best_refined])
    a, b, sse, sst = refined_trials[best_refined]
    critical_l = None
    critical_reason = "no positive crossing"
    if b < 0.0 and a > 0.02 and abs(p) > 1.0e-12:
        x_critical = ((0.02 - a) / b) ** (1.0 / p)
        if x_critical > 0.0 and math.isfinite(x_critical):
            critical_l = scale * x_critical
            critical_reason = "positive crossing"
    elif b >= 0.0:
        critical_reason = "nonnegative power coefficient"
    elif a <= 0.02:
        critical_reason = "asymptote already below 2 percent"
    return {
        "model": "delta = a + b * (L/L0)^p",
        "n": len(rows),
        "L0": scale,
        "a": a,
        "b": b,
        "p": p,
        "r_squared": 1.0 - sse / sst if sst > 0.0 else None,
        "sse": sse,
        "critical_L_at_2pct": critical_l,
        "critical_reason": critical_reason,
        "search_range_p": [-10.0, 10.0],
    }


def window_means(samples: Sequence[float]) -> dict:
    values = np.asarray(samples, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return {}
    n = values.size
    windows = {
        "full": values,
        "first_half": values[: n // 2],
        "second_half": values[n // 2 :],
        "first_75pct": values[: max(1, int(0.75 * n))],
        "last_75pct": values[-max(1, int(0.75 * n)) :],
    }
    return {name: float(np.mean(window)) for name, window in windows.items()}


def _canonical_runs(results_dir: Path) -> dict[str, dict]:
    names = [
        "sah5r2_re1e3_L060_stair.json",
        "sah5r2_re1e3_L060_bfl.json",
        "sah5r2_re1e3_L090_stair.json",
        "sah5r2_re1e3_L090_bfl.json",
        "sah5r2_re1e3_L120_stair.json",
        "sah5r2_re1e3_L120_bfl.json",
    ]
    return {name: recompute_run(results_dir / name) for name in names}


def analyze(results_dir: Path) -> dict:
    runs = _canonical_runs(results_dir)
    points = []
    pairs = {}
    for length in (60, 90, 120):
        stair = runs[f"sah5r2_re1e3_L{length:03d}_stair.json"]
        bfl = runs[f"sah5r2_re1e3_L{length:03d}_bfl.json"]
        delta = paired_delta(stair["C_T"], bfl["C_T"])
        delta.update({"L": float(length), "Re": 1000.0, "Ma": 0.1})
        points.append(delta)
        pairs[str(length)] = {
            "stair": stair,
            "bfl": bfl,
            "delta": delta,
            "both_stationary": stair["stationarity"]["stationary"] and bfl["stationarity"]["stationary"],
        }
    relaxed = {}
    for length in (60, 90, 120):
        for wall in ("stair", "bfl"):
            name = f"sah5r2_re1e3_L{length:03d}_{wall}.json"
            relaxed[name] = recompute_run(results_dir / name, relaxed_gates=True)
    windows = {}
    for name, run in runs.items():
        raw = json.loads((results_dir / name).read_text(encoding="utf-8"))
        windows[name] = window_means([float(row[1]) for row in raw.get("samples", [])])
    geometry = {}
    for length in (60, 90, 120):
        name = f"sah5r2_re1e3_L{length:03d}_stair.json"
        geom = runs[name]["geometry"]
        voxel_cb = _finite_number(geom.get("voxel_prismatic_coefficient"))
        analytic_cb = _finite_number(geom.get("analytic_prismatic_coefficient"))
        geometry[str(length)] = {
            "voxel_cb": voxel_cb,
            "analytic_cb": analytic_cb,
            "relative_difference": abs(voxel_cb - analytic_cb) / analytic_cb if voxel_cb is not None and analytic_cb else None,
            "reported_relative_difference": geom.get("voxel_cb_relative_difference_pct"),
            "within_3pct": bool(voxel_cb is not None and analytic_cb and abs(voxel_cb - analytic_cb) / analytic_cb <= 0.03),
        }
    return {
        "schema": "suboff-chh5-recompute/v1",
        "runs": runs,
        "pairs": pairs,
        "points": points,
        "fits": {
            "free_loglog": fit_loglog(points),
            "linear_delta": fit_linear_delta(points),
            "intercept_power": fit_intercept_power(points),
        },
        "relaxed_gates": relaxed,
        "window_means": windows,
        "geometry": geometry,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("docs/suboff_accuracy/H5R2_results"))
    parser.add_argument("--out-json", type=Path, default=Path("docs/suboff_accuracy/CHH5_recompute.json"))
    args = parser.parse_args()
    payload = analyze(args.results_dir)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out_json), "run_count": len(payload["runs"]), "stationary_count": sum(run["stationarity"]["stationary"] for run in payload["runs"].values())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
