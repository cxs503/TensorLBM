#!/usr/bin/env python3
"""Fail-closed metrics for SUBOFF uniform-versus-rest initial-field studies.

The module replays the four force histories embedded in the X50 evidence and
provides a hardened replacement for the X50 metric API.  It does not run a flow
solver and does not make a stationarity or experimental-drag accuracy claim.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "suboff-initial-field-hardened-metrics/v1"
LANE = "X117"
DEFAULT_X50_JSON = Path("docs/suboff_accuracy/X50_initial_field.json")
DEFAULT_X57_JSON = Path("docs/suboff_accuracy/X57_initial_field_audit.json")
DEFAULT_PREREG = Path("docs/suboff_accuracy/X117_prereg.json")
DEFAULT_OUT_JSON = Path("docs/suboff_accuracy/X117_initial_field_metrics.json")
DEFAULT_OUT_MD = Path("docs/suboff_accuracy/X117_initial_field_metrics.md")
EARLY_STEPS = 40
TAIL_FRACTION = 0.20
BAND_FRACTION = 0.05
MIN_SUSTAINED = 5
L1_RATIO_MAX = 0.50
PERIOD2_RATIO_MAX = 0.20
ZERO_TOL = 1e-15


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _base_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def parse_fx_text(text: str) -> np.ndarray:
    """Parse a dense, one-based, finite ``# step fx fy fz`` history."""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != "# step fx fy fz":
        raise ValueError("missing exact fx header")
    rows: list[list[float]] = []
    for line in lines[1:]:
        fields = line.split()
        if len(fields) != 4:
            raise ValueError("fx row must contain step fx fy fz")
        try:
            rows.append([float(value) for value in fields])
        except ValueError as error:
            raise ValueError("fx row contains a non-numeric value") from error
    if len(rows) < 8:
        raise ValueError("at least eight force samples are required")
    array = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("non-finite force history")
    expected = np.arange(1, len(array) + 1, dtype=np.float64)
    if not np.array_equal(array[:, 0], expected):
        raise ValueError("force steps must be dense integers and start at one")
    return array


def _validate_history(value: Any, name: str) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} history must be real-valued")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} history must be numeric") from error
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"{name} history must have shape (n, 4)")
    if len(array) < 8:
        raise ValueError("at least eight samples are required")
    if not np.isfinite(array).all():
        raise ValueError("non-finite force history")
    expected = np.arange(1, len(array) + 1, dtype=np.float64)
    if not np.array_equal(array[:, 0], expected):
        raise ValueError(
            f"{name} force steps must be dense integers and start at one"
        )
    return array


def _tail_count(n: int) -> int:
    return max(4, int(math.ceil(n * TAIL_FRACTION)))


def _ratio(numerator: float, denominator: float) -> float | None:
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return None
    if abs(denominator) <= ZERO_TOL:
        return None
    value = numerator / denominator
    return value if math.isfinite(value) else None


def _period2_detrended_parity_numpy(values: np.ndarray) -> float:
    steps = np.arange(1, len(values) + 1, dtype=np.float64)
    x_centered = steps - float(np.mean(steps))
    y_centered = values - float(np.mean(values))
    denominator = float(np.dot(x_centered, x_centered))
    slope = float(np.dot(x_centered, y_centered)) / denominator
    detrended = y_centered - slope * x_centered
    even = detrended[1::2]
    odd = detrended[0::2]
    return float(0.5 * abs(float(np.mean(even)) - float(np.mean(odd))))


def _first_sustained_numpy(
    values: np.ndarray, reference: float, min_run: int = MIN_SUSTAINED
) -> int | None:
    inside = np.abs(values - reference) <= BAND_FRACTION * abs(reference)
    run_length = 0
    run_start: int | None = None
    for index, is_inside in enumerate(inside, start=1):
        if bool(is_inside):
            if run_length == 0:
                run_start = index
            run_length += 1
            if run_length >= min_run:
                return run_start
        else:
            run_length = 0
            run_start = None
    return None


def metrics_numpy(uniform: Any, rest: Any) -> dict[str, Any]:
    """Compute hardened metrics after validating both complete histories."""

    uniform_array = _validate_history(uniform, "uniform")
    rest_array = _validate_history(rest, "rest")
    if uniform_array.shape != rest_array.shape:
        raise ValueError("uniform and rest histories must have matching shape")
    if not np.array_equal(uniform_array[:, 0], rest_array[:, 0]):
        raise ValueError("uniform and rest step columns differ")

    n = len(uniform_array)
    tail_n = _tail_count(n)
    early_n = min(EARLY_STEPS, n)
    u = uniform_array[:, 1]
    r = rest_array[:, 1]
    steps = uniform_array[:, 0].astype(np.int64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        common_tail = float(np.mean(np.concatenate((u[-tail_n:], r[-tail_n:]))))
    if not math.isfinite(common_tail):
        raise ValueError("non-finite common tail mean")
    if abs(common_tail) <= ZERO_TOL:
        raise ValueError("common tail mean is zero")

    def one_arm(values: np.ndarray) -> dict[str, Any]:
        early = values[:early_n]
        early_steps = steps[:early_n]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            second_difference = early[1:-1] - 0.5 * (early[:-2] + early[2:])
            projection = float(
                abs(np.mean(((-1.0) ** early_steps) * early))
            )
            second_amplitude = float(0.5 * np.mean(np.abs(second_difference)))
            parity_amplitude = _period2_detrended_parity_numpy(early)
            startup_l1 = float(np.mean(np.abs(early - common_tail)))
            startup_l1_relative = startup_l1 / abs(common_tail)
            tail_mean = float(np.mean(values[-tail_n:]))
        numeric = [
            projection,
            second_amplitude,
            parity_amplitude,
            startup_l1,
            startup_l1_relative,
            tail_mean,
            float(values[-1]),
        ]
        if not all(math.isfinite(item) for item in numeric):
            raise ValueError("non-finite force metric")
        inside = np.flatnonzero(
            np.abs(values - common_tail) <= BAND_FRACTION * abs(common_tail)
        )
        return {
            "tail_mean": tail_mean,
            "last": float(values[-1]),
            "startup_l1": startup_l1,
            "startup_l1_relative": startup_l1_relative,
            "period2_alt_projection_diagnostic": projection,
            "period2_second_difference_diagnostic": second_amplitude,
            "period2_detrended_parity_amplitude": parity_amplitude,
            "first_inside_band_step": int(inside[0] + 1) if len(inside) else None,
            "first_sustained_inside_band_step": _first_sustained_numpy(
                values, common_tail
            ),
        }

    uniform_metrics = one_arm(u)
    rest_metrics = one_arm(r)
    ratios = {
        "startup_l1_rest_over_uniform": _ratio(
            rest_metrics["startup_l1"], uniform_metrics["startup_l1"]
        ),
        "period2_projection_rest_over_uniform_diagnostic": _ratio(
            rest_metrics["period2_alt_projection_diagnostic"],
            uniform_metrics["period2_alt_projection_diagnostic"],
        ),
        "period2_second_difference_rest_over_uniform_diagnostic": _ratio(
            rest_metrics["period2_second_difference_diagnostic"],
            uniform_metrics["period2_second_difference_diagnostic"],
        ),
        "period2_detrended_parity_rest_over_uniform": _ratio(
            rest_metrics["period2_detrended_parity_amplitude"],
            uniform_metrics["period2_detrended_parity_amplitude"],
        ),
    }
    uniform_sustained = uniform_metrics["first_sustained_inside_band_step"]
    rest_sustained = rest_metrics["first_sustained_inside_band_step"]
    sustained_entry_pass = (
        None
        if uniform_sustained is None or rest_sustained is None
        else rest_sustained <= uniform_sustained
    )
    checks = {
        "startup_l1_ratio_pass": (
            ratios["startup_l1_rest_over_uniform"] is not None
            and ratios["startup_l1_rest_over_uniform"] <= L1_RATIO_MAX
        ),
        "period2_detrended_parity_ratio_pass": (
            ratios["period2_detrended_parity_rest_over_uniform"] is not None
            and ratios["period2_detrended_parity_rest_over_uniform"]
            <= PERIOD2_RATIO_MAX
        ),
        "sustained_entry_pass": sustained_entry_pass,
    }
    return {
        "common_tail_mean": common_tail,
        "tail_samples_per_arm": tail_n,
        "early_samples": early_n,
        "uniform": uniform_metrics,
        "rest": rest_metrics,
        "ratios": ratios,
        "hypothesis_checks": checks,
        "transient_removal_supported": bool(
            checks["startup_l1_ratio_pass"]
            and checks["period2_detrended_parity_ratio_pass"]
            and checks["sustained_entry_pass"] is True
        ),
    }


def _parse_fx_rows_python(text: str) -> list[tuple[float, float, float, float]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != "# step fx fy fz":
        raise ValueError("missing exact fx header")
    rows: list[tuple[float, float, float, float]] = []
    for expected_step, line in enumerate(lines[1:], start=1):
        fields = line.split()
        if len(fields) != 4:
            raise ValueError("fx row must contain step fx fy fz")
        try:
            row = tuple(float(value) for value in fields)
        except ValueError as error:
            raise ValueError("fx row contains a non-numeric value") from error
        if not all(math.isfinite(value) for value in row):
            raise ValueError("non-finite force history")
        if row[0] != expected_step:
            raise ValueError("force steps must be dense integers and start at one")
        rows.append(row)
    if len(rows) < 8:
        raise ValueError("at least eight force samples are required")
    return rows


def _mean_python(values: list[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return math.fsum(values) / len(values)


def _period2_detrended_parity_python(values: list[float]) -> float:
    steps = list(range(1, len(values) + 1))
    x_mean = _mean_python([float(step) for step in steps])
    y_mean = _mean_python(values)
    denominator = math.fsum((float(step) - x_mean) ** 2 for step in steps)
    slope = math.fsum(
        (float(step) - x_mean) * (value - y_mean)
        for step, value in zip(steps, values)
    ) / denominator
    detrended = [
        value - (y_mean + slope * (float(step) - x_mean))
        for step, value in zip(steps, values)
    ]
    even = [value for step, value in zip(steps, detrended) if step % 2 == 0]
    odd = [value for step, value in zip(steps, detrended) if step % 2 == 1]
    return float(0.5 * abs(_mean_python(even) - _mean_python(odd)))


def _first_sustained_python(
    values: list[float], reference: float, min_run: int = MIN_SUSTAINED
) -> int | None:
    run_length = 0
    run_start: int | None = None
    for index, value in enumerate(values, start=1):
        if abs(value - reference) <= BAND_FRACTION * abs(reference):
            if run_length == 0:
                run_start = index
            run_length += 1
            if run_length >= min_run:
                return run_start
        else:
            run_length = 0
            run_start = None
    return None


def _metrics_python_impl(uniform_text: str, rest_text: str) -> dict[str, Any]:
    """Independent scalar implementation used to cross-check NumPy metrics."""

    uniform_rows = _parse_fx_rows_python(uniform_text)
    rest_rows = _parse_fx_rows_python(rest_text)
    if len(uniform_rows) != len(rest_rows):
        raise ValueError("uniform and rest histories must have matching shape")
    if [row[0] for row in uniform_rows] != [row[0] for row in rest_rows]:
        raise ValueError("uniform and rest step columns differ")
    n = len(uniform_rows)
    tail_n = _tail_count(n)
    early_n = min(EARLY_STEPS, n)
    u = [row[1] for row in uniform_rows]
    r = [row[1] for row in rest_rows]
    steps = [int(row[0]) for row in uniform_rows]
    common_tail = _mean_python(u[-tail_n:] + r[-tail_n:])
    if not math.isfinite(common_tail):
        raise ValueError("non-finite common tail mean")
    if abs(common_tail) <= ZERO_TOL:
        raise ValueError("common tail mean is zero")

    def one_arm(values: list[float]) -> dict[str, Any]:
        early = values[:early_n]
        early_steps = steps[:early_n]
        second = [
            early[index] - 0.5 * (early[index - 1] + early[index + 1])
            for index in range(1, len(early) - 1)
        ]
        projection = abs(
            math.fsum(
                ((-1.0) ** step) * value
                for step, value in zip(early_steps, early)
            )
            / early_n
        )
        second_amplitude = 0.5 * _mean_python([abs(value) for value in second])
        parity_amplitude = _period2_detrended_parity_python(early)
        startup_l1 = _mean_python([abs(value - common_tail) for value in early])
        tail_mean = _mean_python(values[-tail_n:])
        numeric = [
            projection,
            second_amplitude,
            parity_amplitude,
            startup_l1,
            tail_mean,
            values[-1],
        ]
        if not all(math.isfinite(item) for item in numeric):
            raise ValueError("non-finite force metric")
        first_touch = next(
            (
                index
                for index, value in enumerate(values, start=1)
                if abs(value - common_tail) <= BAND_FRACTION * abs(common_tail)
            ),
            None,
        )
        return {
            "tail_mean": tail_mean,
            "last": values[-1],
            "startup_l1": startup_l1,
            "startup_l1_relative": startup_l1 / abs(common_tail),
            "period2_alt_projection_diagnostic": projection,
            "period2_second_difference_diagnostic": second_amplitude,
            "period2_detrended_parity_amplitude": parity_amplitude,
            "first_inside_band_step": first_touch,
            "first_sustained_inside_band_step": _first_sustained_python(
                values, common_tail
            ),
        }

    uniform_metrics = one_arm(u)
    rest_metrics = one_arm(r)
    ratios = {
        "startup_l1_rest_over_uniform": _ratio(
            rest_metrics["startup_l1"], uniform_metrics["startup_l1"]
        ),
        "period2_projection_rest_over_uniform_diagnostic": _ratio(
            rest_metrics["period2_alt_projection_diagnostic"],
            uniform_metrics["period2_alt_projection_diagnostic"],
        ),
        "period2_second_difference_rest_over_uniform_diagnostic": _ratio(
            rest_metrics["period2_second_difference_diagnostic"],
            uniform_metrics["period2_second_difference_diagnostic"],
        ),
        "period2_detrended_parity_rest_over_uniform": _ratio(
            rest_metrics["period2_detrended_parity_amplitude"],
            uniform_metrics["period2_detrended_parity_amplitude"],
        ),
    }
    uniform_sustained = uniform_metrics["first_sustained_inside_band_step"]
    rest_sustained = rest_metrics["first_sustained_inside_band_step"]
    sustained_entry_pass = (
        None
        if uniform_sustained is None or rest_sustained is None
        else rest_sustained <= uniform_sustained
    )
    checks = {
        "startup_l1_ratio_pass": (
            ratios["startup_l1_rest_over_uniform"] is not None
            and ratios["startup_l1_rest_over_uniform"] <= L1_RATIO_MAX
        ),
        "period2_detrended_parity_ratio_pass": (
            ratios["period2_detrended_parity_rest_over_uniform"] is not None
            and ratios["period2_detrended_parity_rest_over_uniform"]
            <= PERIOD2_RATIO_MAX
        ),
        "sustained_entry_pass": sustained_entry_pass,
    }
    return {
        "common_tail_mean": common_tail,
        "tail_samples_per_arm": tail_n,
        "early_samples": early_n,
        "uniform": uniform_metrics,
        "rest": rest_metrics,
        "ratios": ratios,
        "hypothesis_checks": checks,
        "transient_removal_supported": bool(
            checks["startup_l1_ratio_pass"]
            and checks["period2_detrended_parity_ratio_pass"]
            and checks["sustained_entry_pass"] is True
        ),
    }


def metrics_python(uniform_text: str, rest_text: str) -> dict[str, Any]:
    """Scalar cross-check with overflow converted to a fail-closed ValueError."""

    try:
        return _metrics_python_impl(uniform_text, rest_text)
    except OverflowError as error:
        raise ValueError("non-finite force metric") from error


def _flatten_numeric(value: Any, path: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        rows: list[tuple[str, Any]] = []
        for key in sorted(value):
            rows.extend(_flatten_numeric(value[key], f"{path}/{key}"))
        return rows
    return [(path or "<root>", value)]


def compare_metrics(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """Compare two metric payloads with a frozen 1e-12 relative gate."""

    actual_flat = dict(_flatten_numeric(actual))
    expected_flat = dict(_flatten_numeric(expected))
    mismatches: list[dict[str, Any]] = []
    max_relative = 0.0
    for path in sorted(set(actual_flat) | set(expected_flat)):
        if path not in actual_flat or path not in expected_flat:
            mismatches.append(
                {
                    "path": path,
                    "expected": expected_flat.get(path),
                    "actual": actual_flat.get(path),
                }
            )
            continue
        observed = actual_flat[path]
        reference = expected_flat[path]
        if isinstance(reference, bool) or reference is None or isinstance(reference, str):
            if observed != reference:
                mismatches.append(
                    {"path": path, "expected": reference, "actual": observed}
                )
            continue
        observed_float = float(observed)
        reference_float = float(reference)
        if not math.isfinite(observed_float) or not math.isfinite(reference_float):
            mismatches.append(
                {
                    "path": path,
                    "expected": reference,
                    "actual": observed,
                    "rel_diff": None,
                }
            )
            continue
        difference = abs(observed_float - reference_float)
        if difference == 0.0:
            relative = 0.0
        elif reference_float == 0.0:
            mismatches.append(
                {
                    "path": path,
                    "expected": reference,
                    "actual": observed,
                    "rel_diff": None,
                }
            )
            continue
        else:
            relative = difference / abs(reference_float)
        max_relative = max(max_relative, relative)
        if not math.isclose(
            observed_float, reference_float, rel_tol=1e-12, abs_tol=1e-15
        ):
            mismatches.append(
                {
                    "path": path,
                    "expected": reference,
                    "actual": observed,
                    "rel_diff": relative,
                }
            )
    return {
        "max_relative_diff": max_relative,
        "mismatches": mismatches,
        "pass": not mismatches and max_relative <= 1e-12,
    }


def _x50_projection(repo_root: Path) -> dict[str, Any]:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tools.suboff_accuracy import x50_initial_field

    n = 80
    steps = np.arange(1, n + 1, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)

    gapped = steps.copy()
    gapped[2] = 4.0
    gapped_uniform = np.column_stack((gapped, np.ones(n), zeros, zeros))
    gapped_rest = np.column_stack((steps, np.ones(n), zeros, zeros))
    try:
        x50_gapped = x50_initial_field.metrics_numpy(gapped_uniform, gapped_rest)
        x50_gapped_error = None
    except ValueError as error:
        x50_gapped = None
        x50_gapped_error = str(error)
    try:
        metrics_numpy(gapped_uniform, gapped_rest)
        x117_gapped_rejected = False
        x117_gapped_error = None
    except ValueError as error:
        x117_gapped_rejected = True
        x117_gapped_error = str(error)

    uniform_touch = np.ones(n, dtype=np.float64)
    rest_touch = np.ones(n, dtype=np.float64)
    uniform_touch[1:60] = 10.0
    rest_touch[2:60] = 10.0
    touch_uniform = np.column_stack((steps, uniform_touch, zeros, zeros))
    touch_rest = np.column_stack((steps, rest_touch, zeros, zeros))
    x50_touch = x50_initial_field.metrics_numpy(touch_uniform, touch_rest)
    x117_touch = metrics_numpy(touch_uniform, touch_rest)

    uniform_trend = 1.0 + 0.01 * steps
    rest_trend = 1.0 + 0.001 * steps
    trend_uniform = np.column_stack((steps, uniform_trend, zeros, zeros))
    trend_rest = np.column_stack((steps, rest_trend, zeros, zeros))
    x50_trend = x50_initial_field.metrics_numpy(trend_uniform, trend_rest)
    x117_trend = metrics_numpy(trend_uniform, trend_rest)

    return {
        "non_dense_steps": {
            "x50_accepted": x50_gapped is not None,
            "x50_error": x50_gapped_error,
            "x117_rejected": x117_gapped_rejected,
            "x117_error": x117_gapped_error,
            "defect_reproduced": x50_gapped is not None and x117_gapped_rejected,
        },
        "single_touch_entry": {
            "x50_uniform_first_step": x50_touch["uniform"][
                "first_inside_band_step"
            ],
            "x50_rest_first_step": x50_touch["rest"]["first_inside_band_step"],
            "x50_first_entry_pass": x50_touch["hypothesis_checks"][
                "first_entry_pass"
            ],
            "x117_uniform_first_touch": x117_touch["uniform"][
                "first_inside_band_step"
            ],
            "x117_uniform_sustained_step": x117_touch["uniform"][
                "first_sustained_inside_band_step"
            ],
            "x117_rest_sustained_step": x117_touch["rest"][
                "first_sustained_inside_band_step"
            ],
            "defect_reproduced": bool(
                x50_touch["uniform"]["first_inside_band_step"] == 1
                and x117_touch["uniform"]["first_sustained_inside_band_step"] == 61
            ),
        },
        "linear_trend_projection": {
            "x50_ratio": x50_trend["ratios"][
                "period2_alt_rest_over_uniform"
            ],
            "x50_period2_ratio_pass": x50_trend["hypothesis_checks"][
                "period2_alt_ratio_pass"
            ],
            "x117_detrended_ratio": x117_trend["ratios"][
                "period2_detrended_parity_rest_over_uniform"
            ],
            "x117_period2_ratio_pass": x117_trend["hypothesis_checks"][
                "period2_detrended_parity_ratio_pass"
            ],
            "x117_transient_removal_supported": x117_trend[
                "transient_removal_supported"
            ],
            "defect_reproduced": bool(
                x50_trend["hypothesis_checks"]["period2_alt_ratio_pass"]
                and not x117_trend["hypothesis_checks"][
                    "period2_detrended_parity_ratio_pass"
                ]
                and not x117_trend["transient_removal_supported"]
            ),
        },
        "n_defects_reproduced": 0,
    }


def _adversarial_cases() -> list[dict[str, Any]]:
    n = 80
    steps = np.arange(1, n + 1, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)
    base_u = np.column_stack((steps, np.ones(n), zeros, zeros))
    base_r = np.column_stack((steps, np.ones(n), zeros, zeros))

    def mutated(column: int, index: int, value: float) -> np.ndarray:
        result = base_u.copy()
        result[index, column] = value
        return result

    cases: list[tuple[str, Any, Any, str]] = [
        ("shape_1d", base_u[:, 1], base_r[:, 1], "reject"),
        ("mismatched_shapes", base_u, base_r[:-1], "reject"),
        ("wrong_columns", base_u[:, :3], base_r[:, :3], "reject"),
        ("too_few_samples", base_u[:7], base_r[:7], "reject"),
        ("nonfinite_uniform", mutated(1, 3, float("nan")), base_r, "reject"),
        ("nonfinite_rest", base_u, mutated(1, 3, float("inf")), "reject"),
        (
            "complex_uniform",
            np.column_stack((steps, np.ones(n, dtype=np.complex128), zeros, zeros)),
            base_r,
            "reject",
        ),
        ("nondense_uniform_steps", mutated(0, 2, 4.0), base_r, "reject"),
        ("nondense_rest_steps", base_u, mutated(0, 2, 4.0), "reject"),
        ("differing_step_columns", base_u, mutated(0, 2, 2.5), "reject"),
        ("noninteger_uniform_step", mutated(0, 2, 2.5), base_r, "reject"),
        (
            "zero_common_tail",
            np.column_stack((steps, np.zeros(n), zeros, zeros)),
            np.column_stack((steps, np.zeros(n), zeros, zeros)),
            "reject",
        ),
        (
            "overflow_metric",
            np.column_stack((steps, np.full(n, 1e308), zeros, zeros)),
            np.column_stack((steps, np.full(n, 1e308), zeros, zeros)),
            "reject",
        ),
        (
            "pure_linear_trend_false_pass",
            np.column_stack((steps, 1.0 + 0.01 * steps, zeros, zeros)),
            np.column_stack((steps, 1.0 + 0.001 * steps, zeros, zeros)),
            "block_false_pass",
        ),
        (
            "single_touch_not_sustained",
            np.column_stack(
                (steps, np.concatenate(([1.0], np.full(59, 10.0), np.ones(20))), zeros, zeros)
            ),
            np.column_stack(
                (steps, np.concatenate(([1.0, 1.0], np.full(58, 10.0), np.ones(20))), zeros, zeros)
            ),
            "correct_metric",
        ),
        (
            "no_sustained_entry",
            np.column_stack((steps, np.where(steps % 2 == 0, 9.0, 11.0), zeros, zeros)),
            np.column_stack((steps, np.where(steps % 2 == 0, 9.0, 11.0), zeros, zeros)),
            "block_false_pass",
        ),
        (
            "constant_zero_transient",
            base_u,
            base_r,
            "block_false_pass",
        ),
    ]
    results: list[dict[str, Any]] = []
    for name, uniform, rest, expected in cases:
        rejected = False
        error: str | None = None
        metric: dict[str, Any] | None = None
        try:
            metric = metrics_numpy(uniform, rest)
        except ValueError as caught:
            rejected = True
            error = str(caught)
        if expected == "reject":
            passed = rejected
        elif expected == "block_false_pass":
            passed = metric is not None and not metric["transient_removal_supported"]
        else:
            passed = bool(
                metric is not None
                and metric["uniform"]["first_inside_band_step"] == 1
                and metric["uniform"]["first_sustained_inside_band_step"] == 61
            )
        results.append(
            {
                "name": name,
                "expected": expected,
                "rejected": rejected,
                "error": error,
                "transient_removal_supported": (
                    None if metric is None else metric["transient_removal_supported"]
                ),
                "first_touch": (
                    None
                    if metric is None
                    else metric["uniform"]["first_inside_band_step"]
                ),
                "first_sustained": (
                    None
                    if metric is None
                    else metric["uniform"]["first_sustained_inside_band_step"]
                ),
                "pass": passed,
            }
        )
    return results


def _x50_comparison(source_metrics: dict[str, Any], hardened: dict[str, Any]) -> dict[str, Any]:
    mapping = {
        "common_tail_mean": "common_tail_mean",
        "tail_samples_per_arm": "tail_samples_per_arm",
        "early_samples": "early_samples",
        "uniform.tail_mean": "uniform.tail_mean",
        "uniform.last": "uniform.last",
        "uniform.startup_l1": "uniform.startup_l1",
        "uniform.startup_l1_relative": "uniform.startup_l1_relative",
        "uniform.period2_alt_projection": "uniform.period2_alt_projection_diagnostic",
        "uniform.period2_detrended_amplitude": "uniform.period2_second_difference_diagnostic",
        "uniform.first_inside_band_step": "uniform.first_inside_band_step",
        "rest.tail_mean": "rest.tail_mean",
        "rest.last": "rest.last",
        "rest.startup_l1": "rest.startup_l1",
        "rest.startup_l1_relative": "rest.startup_l1_relative",
        "rest.period2_alt_projection": "rest.period2_alt_projection_diagnostic",
        "rest.period2_detrended_amplitude": "rest.period2_second_difference_diagnostic",
        "rest.first_inside_band_step": "rest.first_inside_band_step",
        "ratios.startup_l1_rest_over_uniform": "ratios.startup_l1_rest_over_uniform",
        "ratios.period2_alt_rest_over_uniform": "ratios.period2_projection_rest_over_uniform_diagnostic",
        "ratios.period2_detrended_rest_over_uniform": "ratios.period2_second_difference_rest_over_uniform_diagnostic",
    }

    def get(data: dict[str, Any], path: str) -> Any:
        for part in path.split("."):
            data = data[part]
        return data

    projected = {key: get(hardened, value) for key, value in mapping.items()}
    return compare_metrics(projected, {key: get(source_metrics, key) for key in mapping})


def build_payload(
    repo_root: Path,
    generated_utc: str | None = None,
    base_commit: str | None = None,
) -> dict[str, Any]:
    x50_path = repo_root / DEFAULT_X50_JSON
    x57_path = repo_root / DEFAULT_X57_JSON
    prereg_path = repo_root / DEFAULT_PREREG
    x50_bytes = x50_path.read_bytes()
    x57_bytes = x57_path.read_bytes()
    prereg_bytes = prereg_path.read_bytes()
    source = json.loads(x50_bytes)
    x57 = json.loads(x57_bytes)
    prereg = json.loads(prereg_bytes)
    if source.get("lane") != "X50":
        raise ValueError("source evidence is not lane X50")
    if x57.get("lane") != "X57":
        raise ValueError("audit evidence is not lane X57")
    if prereg.get("lane") != LANE:
        raise ValueError("preregistration is not lane X117")

    cases: list[dict[str, Any]] = []
    for case in source["cases"]:
        config = case["config"]
        histories: dict[str, Any] = {}
        texts: dict[str, str] = {}
        for arm in ("uniform", "rest"):
            run = case["runs"][arm]
            text = run["fx_text"]
            texts[arm] = text
            array = parse_fx_text(text)
            histories[arm] = {
                "fx_sha256": _sha256_text(text),
                "source_fx_sha256": run["fx_sha256"],
                "sha_match": _sha256_text(text) == run["fx_sha256"],
                "n_samples": int(len(array)),
                "first_step": int(array[0, 0]),
                "last_step": int(array[-1, 0]),
                "finite": bool(np.isfinite(array).all()),
            }
        numpy_metrics = metrics_numpy(
            parse_fx_text(texts["uniform"]), parse_fx_text(texts["rest"])
        )
        python_metrics = metrics_python(texts["uniform"], texts["rest"])
        independent = compare_metrics(numpy_metrics, python_metrics)
        x50_comparison = _x50_comparison(case["metrics"], numpy_metrics)
        flow_through = (
            float(config["steps"]) * float(config["u_in"]) / float(case["L"])
        )
        warmup_flow_through = (
            float(config["warmup_steps"]) * float(config["u_in"]) / float(case["L"])
        )
        # The X50 artifact contains no split-half/trend/CI95 triple, so a
        # stationarity claim is not admissible even if a label is present.
        stationary = False
        cases.append(
            {
                "L": float(case["L"]),
                "config": config,
                "histories": histories,
                "metrics": numpy_metrics,
                "independent_recompute": independent,
                "x50_metric_comparison": x50_comparison,
                "flow_through": flow_through,
                "warmup_flow_through": warmup_flow_through,
                "stationary": stationary,
                "stationarity_reason": (
                    "未定常: warmup<2 flow-through, total flow-through<5, "
                    "and no valid eight-block CI95"
                ),
                "C_T": None,
            }
        )

    defects = _x50_projection(repo_root)
    defects["n_defects_reproduced"] = sum(
        int(defects[name]["defect_reproduced"])
        for name in (
            "non_dense_steps",
            "single_touch_entry",
            "linear_trend_projection",
        )
    )
    adversarial = _adversarial_cases()
    max_independent = max(
        (case["independent_recompute"]["max_relative_diff"] for case in cases),
        default=0.0,
    )
    max_x50 = max(
        (case["x50_metric_comparison"]["max_relative_diff"] for case in cases),
        default=0.0,
    )
    summary = {
        "n_cases": len(cases),
        "n_force_histories": 2 * len(cases),
        "n_history_sha_matches": sum(
            int(histories[arm]["sha_match"])
            for case in cases
            for histories in [case["histories"]]
            for arm in ("uniform", "rest")
        ),
        "max_independent_recompute_rel_diff": max_independent,
        "max_x50_metric_rel_diff": max_x50,
        "n_not_stationary": sum(not case["stationary"] for case in cases),
        "n_transient_removal_supported": sum(
            case["metrics"]["transient_removal_supported"] for case in cases
        ),
        "n_x57_defects_reproduced": defects["n_defects_reproduced"],
        "n_adversarial_cases": len(adversarial),
        "n_adversarial_passed": sum(int(case["pass"]) for case in adversarial),
        "all_adversarial_passed": all(case["pass"] for case in adversarial),
        "all_independent_recomputes_pass": all(
            case["independent_recompute"]["pass"] for case in cases
        ),
        "all_x50_comparisons_pass": all(
            case["x50_metric_comparison"]["pass"] for case in cases
        ),
    }
    return {
        "schema": SCHEMA,
        "lane": LANE,
        "generated_utc": generated_utc
        or dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_commit": base_commit or _base_commit(repo_root),
        "scope": (
            "Static replay of four embedded X50 force histories plus synthetic "
            "adversarial probes; 0 solver steps, 0 remote jobs, no C_T accuracy claim"
        ),
        "source_artifacts": [
            {
                "path": DEFAULT_X50_JSON.as_posix(),
                "sha256": _sha256_bytes(x50_bytes),
            },
            {
                "path": DEFAULT_X57_JSON.as_posix(),
                "sha256": _sha256_bytes(x57_bytes),
            },
            {
                "path": DEFAULT_PREREG.as_posix(),
                "sha256": _sha256_bytes(prereg_bytes),
            },
        ],
        "preregistration": prereg,
        "metric_definitions": {
            "startup_l1": "mean absolute early-window deviation from pooled tail mean",
            "period2_primary": (
                "half the absolute even/odd mean difference after least-squares "
                "linear detrending of the early window"
            ),
            "first_entry": (
                f"start of the first run of at least {MIN_SUSTAINED} consecutive "
                "samples inside the +/-5% band"
            ),
            "support_rule": (
                "startup ratio<=0.50 AND detrended-parity ratio<=0.20 AND "
                "sustained-entry comparison is true"
            ),
            "ct_normalization": "not_applicable_no_C_T_reported",
        },
        "thresholds": {
            "early_steps": EARLY_STEPS,
            "tail_fraction": TAIL_FRACTION,
            "band_fraction": BAND_FRACTION,
            "min_sustained": MIN_SUSTAINED,
            "startup_l1_rest_over_uniform_max": L1_RATIO_MAX,
            "period2_detrended_parity_rest_over_uniform_max": PERIOD2_RATIO_MAX,
            "independent_recompute_rel_tol": 1e-12,
        },
        "cases": cases,
        "x57_defect_projection": defects,
        "adversarial_cases": adversarial,
        "summary": summary,
        "disposition": (
            "X117 delivers a replacement API that corrects the three X57 metric "
            "defects without changing the X50 negative micro-run conclusion; "
            "caller migration and physical drag accuracy remain untested"
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X117 — hardened initial-field metrics for SUBOFF",
        "",
        f"Generated UTC: {payload['generated_utc']}",
        "",
        "## Scope and method",
        "",
        payload["scope"],
        "",
        "Both step columns must be dense, one-based, integer, matching, and finite. "
        "The period-2 decision uses the detrended-parity amplitude; the legacy "
        "projection and second difference are retained only as diagnostics. Entry "
        "requires five consecutive in-band samples. A support claim additionally "
        "requires a non-null sustained-entry comparison.",
        "",
        "## Replayed X50 histories",
        "",
        "| L | SHA matches | independent max rel diff | X50 metric max rel diff | flow-through | stationary | supports removal |",
        "|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for case in payload["cases"]:
        matches = sum(
            int(case["histories"][arm]["sha_match"])
            for arm in ("uniform", "rest")
        )
        lines.append(
            f"| {case['L']:g} | {matches}/2 | "
            f"{case['independent_recompute']['max_relative_diff']:.12g} | "
            f"{case['x50_metric_comparison']['max_relative_diff']:.12g} | "
            f"{case['flow_through']:.12g} | {case['stationary']} | "
            f"{case['metrics']['transient_removal_supported']} |"
        )
    lines.extend(
        [
            "",
            "| L | startup-L1 ratio | projection ratio (diagnostic) | second-difference ratio (diagnostic) | detrended-parity ratio (primary) | uniform sustained entry | rest sustained entry |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case in payload["cases"]:
        metric = case["metrics"]
        lines.append(
            f"| {case['L']:g} | "
            f"{metric['ratios']['startup_l1_rest_over_uniform']:.12g} | "
            f"{metric['ratios']['period2_projection_rest_over_uniform_diagnostic']:.12g} | "
            f"{metric['ratios']['period2_second_difference_rest_over_uniform_diagnostic']:.12g} | "
            f"{metric['ratios']['period2_detrended_parity_rest_over_uniform']:.12g} | "
            f"{metric['uniform']['first_sustained_inside_band_step']} | "
            f"{metric['rest']['first_sustained_inside_band_step']} |"
        )
    defects = payload["x57_defect_projection"]
    lines.extend(
        [
            "",
            "## X57 defect reproduction and remediation",
            "",
            f"- Non-dense steps: X50 accepted = **{defects['non_dense_steps']['x50_accepted']}**; X117 rejected = **{defects['non_dense_steps']['x117_rejected']}**.",
            f"- Single-point touch: X50 first step = **{defects['single_touch_entry']['x50_uniform_first_step']}**; X117 first sustained step = **{defects['single_touch_entry']['x117_uniform_sustained_step']}**.",
            f"- Pure linear trend: X50 period-2 pass = **{defects['linear_trend_projection']['x50_period2_ratio_pass']}**; X117 detrended ratio = **{defects['linear_trend_projection']['x117_detrended_ratio']}** and support = **{defects['linear_trend_projection']['x117_transient_removal_supported']}**.",
            f"- Defects reproduced: **{summary['n_x57_defects_reproduced']}/3**.",
            "",
            "## Adversarial gate",
            "",
            f"Predeclared invalid-input and false-pass cases passed: **{summary['n_adversarial_passed']}/{summary['n_adversarial_cases']}**.",
            "",
            "| case | expected | rejected | support | first touch | first sustained | pass |",
            "|---|---|:---:|---:|---:|---:|:---:|",
        ]
    )
    for case in payload["adversarial_cases"]:
        lines.append(
            f"| {case['name']} | {case['expected']} | {case['rejected']} | "
            f"{case['transient_removal_supported']} | {case['first_touch']} | "
            f"{case['first_sustained']} | {case['pass']} |"
        )
    lines.extend(
        [
            "",
            "## Decision and limits",
            "",
            f"- History SHA matches: **{summary['n_history_sha_matches']}/{summary['n_force_histories']}**.",
            f"- Maximum independent recompute relative difference: **{summary['max_independent_recompute_rel_diff']:.12g}** (gate <=1e-12).",
            f"- Maximum comparison to mapped X50 metrics: **{summary['max_x50_metric_rel_diff']:.12g}**.",
            f"- Not stationary: **{summary['n_not_stationary']}/{summary['n_cases']}**; supporting transient removal: **{summary['n_transient_removal_supported']}/{summary['n_cases']}**.",
            "- No solver step, field solution, remote job, stationarity triple, grid study, or experimental C_T comparison was performed.",
            "- The result is limited to the four archived L=12/20, Re=1000, 80-step histories and the synthetic probes.",
            "",
            f"Disposition: {payload['disposition']}. Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def check_payload(actual: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    if actual == expected:
        return []
    errors: list[str] = []
    if set(actual) != set(expected):
        errors.append("<root keys>")
    for key in sorted(set(actual) & set(expected)):
        if actual[key] != expected[key]:
            errors.append(f"/{key}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "check", "selftest"))
    args = parser.parse_args(argv)
    repo_root = _repo_root()
    if args.command == "selftest":
        payload = build_payload(repo_root)
        ok = bool(
            payload["summary"]["n_history_sha_matches"] == 4
            and payload["summary"]["n_x57_defects_reproduced"] == 3
            and payload["summary"]["all_adversarial_passed"]
            and payload["summary"]["all_independent_recomputes_pass"]
            and payload["summary"]["all_x50_comparisons_pass"]
        )
        print(json.dumps({"selftest": "PASS" if ok else "FAIL", "summary": payload["summary"]}, ensure_ascii=False))
        return 0 if ok else 1
    out_json = repo_root / DEFAULT_OUT_JSON
    out_md = repo_root / DEFAULT_OUT_MD
    if args.command == "run":
        payload = build_payload(repo_root)
        out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        out_md.write_text(render_markdown(payload), encoding="utf-8")
        print(json.dumps({"written": [str(DEFAULT_OUT_JSON), str(DEFAULT_OUT_MD)], "summary": payload["summary"]}, ensure_ascii=False))
        return 0
    actual = json.loads(out_json.read_text(encoding="utf-8"))
    expected = build_payload(
        repo_root,
        generated_utc=actual.get("generated_utc"),
        base_commit=actual.get("base_commit"),
    )
    errors = check_payload(actual, expected)
    expected_md = render_markdown(actual)
    if out_md.read_text(encoding="utf-8") != expected_md:
        errors.append("/markdown")
    print(json.dumps({"check": "PASS" if not errors else "FAIL", "errors": errors, "summary": actual.get("summary")}, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
