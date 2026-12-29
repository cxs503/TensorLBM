#!/usr/bin/env python3
"""X59 - exact, fail-closed SUBOFF stationarity gate.

This module implements the frozen protocol without the two failure modes found
by X54: fractional flow-through times are never truncated when complete blocks
are counted, and the Student-t critical value is used for every block count.
It also replays the X54 synthetic corpus and audits the archived benchmark
force series without running a flow solver.

Usage:
    python3 tools/suboff_accuracy/x59_stationarity_gate.py --selftest
    python3 tools/suboff_accuracy/x59_stationarity_gate.py
    python3 tools/suboff_accuracy/x59_stationarity_gate.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
X46_EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X46_bench_stationarity.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X59_stationarity_gate.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X59_stationarity_gate.md"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _scale(values: Sequence[float]) -> float:
    value = abs(_mean(values))
    return value if value > 1.0e-30 else 1.0e-30


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function."""
    max_iter = 500
    eps = 1.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise ArithmeticError("incomplete-beta continued fraction did not converge")


def _regularized_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf_positive(t: float, dof: int) -> float:
    x = dof / (dof + t * t)
    return 1.0 - 0.5 * _regularized_beta(dof / 2.0, 0.5, x)


@lru_cache(maxsize=None)
def student_t_ppf975(dof: int) -> float:
    """Return the two-sided Student-t 97.5% quantile without SciPy."""
    if not isinstance(dof, int) or isinstance(dof, bool) or dof < 1:
        raise ValueError("dof must be a positive integer")
    lo = 0.0
    hi = 1.0
    while _student_t_cdf_positive(hi, dof) < 0.975:
        hi *= 2.0
        if hi > 1.0e12:
            raise ArithmeticError("failed to bracket Student-t quantile")
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf_positive(mid, dof) < 0.975:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _half_mean_drift_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    split = len(values) // 2
    return abs(_mean(values[split:]) - _mean(values[:split])) / _scale(values) * 100.0


def _trend_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    half = values[len(values) // 2 :]
    m = len(half)
    if m < 2:
        return math.inf
    x_mean = (m - 1) / 2.0
    denominator = sum((index - x_mean) ** 2 for index in range(m))
    if denominator <= 0.0:
        return math.inf
    y_mean = _mean(half)
    slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(half)) / denominator
    return abs(slope) * m / _scale(values) * 100.0


def _complete_ftt_block_count(n_samples: int, ftt_steps: float) -> int:
    """Count complete blocks using the untruncated flow-through time."""
    return int(math.floor(n_samples / ftt_steps + 1.0e-12))


def _ftt_block_bounds(index: int, ftt_steps: float) -> tuple[int, int]:
    """Map an ideal-time FTT block to a half-open discrete sample range.

    A sample exactly on a boundary belongs to the later block.  The small
    tolerance only removes binary round-off at mathematically exact boundaries.
    """
    start = int(math.ceil(index * ftt_steps - 1.0e-12))
    end = int(math.ceil((index + 1) * ftt_steps - 1.0e-12))
    return start, end


def _ci95_from_blocks(
    block_means: Sequence[float], *, normal_approximation: bool = False
) -> tuple[float, float, float]:
    n_blocks = len(block_means)
    if n_blocks < 2:
        raise ValueError("at least two block means are required")
    block_mean = _mean(block_means)
    scale = abs(block_mean) if abs(block_mean) > 1.0e-30 else 1.0e-30
    variance = sum((value - block_mean) ** 2 for value in block_means) / (n_blocks - 1)
    standard_error_pct = math.sqrt(variance / n_blocks) / scale * 100.0
    critical = 1.96 if normal_approximation else student_t_ppf975(n_blocks - 1)
    return critical * standard_error_pct, critical, standard_error_pct


def assess_stationarity(
    values: Sequence[float],
    *,
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: float,
    ci_threshold_pct: float = 1.0,
    half_window_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    min_blocks: int = 8,
    min_window_fraction: float = 0.20,
) -> dict[str, Any]:
    """Assess one complete C_T series using the frozen protocol contract."""
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool):
        raise ValueError("warmup_steps must be an integer")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    if not math.isfinite(flow_through_steps) or flow_through_steps < 1.0:
        raise ValueError("flow_through_steps must be finite and at least one step")
    if not isinstance(min_blocks, int) or isinstance(min_blocks, bool) or min_blocks < 2:
        raise ValueError("min_blocks must be an integer of at least two")
    if not 0.0 < min_window_fraction <= 1.0:
        raise ValueError("min_window_fraction must be in (0, 1]")
    for name, value in (
        ("ci_threshold_pct", ci_threshold_pct),
        ("half_window_diff_threshold_pct", half_window_diff_threshold_pct),
        ("trend_threshold_pct", trend_threshold_pct),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if len(array) != total_steps:
        raise ValueError("len(values) must equal total_steps")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must all be finite")

    post = [float(value) for value in array[warmup_steps:]]
    n_post = len(post)
    n_complete = _complete_ftt_block_count(n_post, flow_through_steps)
    block_bounds: list[list[int]] = []
    block_means: list[float] = []
    if n_complete >= min_blocks:
        for index in range(n_complete):
            start, end = _ftt_block_bounds(index, flow_through_steps)
            if start < 0 or end > n_post or end <= start:
                raise ArithmeticError("invalid discrete FTT block boundary")
            block_bounds.append([start, end])
            block_means.append(_mean(post[start:end]))

    ci95, t_critical, standard_error_pct = (
        _ci95_from_blocks(block_means) if block_means else (None, None, None)
    )
    ci95_normal, _, _ = (
        _ci95_from_blocks(block_means, normal_approximation=True)
        if block_means
        else (None, None, None)
    )
    drift = _half_mean_drift_pct(post) if post else math.inf
    trend = _trend_pct(post) if post else math.inf
    warmup_ftt = warmup_steps / flow_through_steps
    window_fraction = n_post / total_steps
    warmup_ok = warmup_ftt >= 2.0
    window_ok = window_fraction >= min_window_fraction
    split_trend_ok = (
        drift <= half_window_diff_threshold_pct and trend <= trend_threshold_pct
    )
    ci_ok = ci95 is not None and ci95 <= ci_threshold_pct
    finite_metrics = math.isfinite(drift) and math.isfinite(trend)
    stationary = bool(
        n_post >= 2
        and warmup_ok
        and window_ok
        and split_trend_ok
        and ci_ok
        and finite_metrics
    )

    reasons: list[str] = []
    if not warmup_ok:
        reasons.append("warmup_lt_2_ftt")
    if not window_ok:
        reasons.append("window_lt_20pct")
    if not split_trend_ok:
        reasons.append("split_or_trend_exceeds_threshold")
    if n_complete < min_blocks:
        reasons.append("fewer_than_required_complete_ftt_blocks")
    elif not ci_ok:
        reasons.append("ci95_exceeds_threshold")
    if not finite_metrics:
        reasons.append("nonfinite_metric")

    return {
        "stationary": stationary,
        "stationarity_verdict": "stationary" if stationary else "not_stationary",
        "flow_through_steps": flow_through_steps,
        "warmup_steps": warmup_steps,
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "n_post_warmup_samples": n_post,
        "n_complete_ftt_blocks": n_complete,
        "ftt_block_bounds": block_bounds,
        "ftt_block_means": block_means,
        "half_mean_drift_pct": drift,
        "trend_pct": trend,
        "ci95_pct_ftt_blocks": ci95,
        "ci95_pct_normal_approx": ci95_normal,
        "t_critical_975": t_critical,
        "standard_error_pct": standard_error_pct,
        "post_warmup_mean": _mean(post) if post else None,
        "precondition_warmup_ge_2ftt": warmup_ok,
        "precondition_window_ge_20pct": window_ok,
        "item2_split_half_le_2pct_and_trend_le_1pct": split_trend_ok,
        "item3_ci95_ftt_le_1pct": ci_ok,
        "reasons": reasons,
    }


def _constant_case(
    name: str,
    *,
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: float,
    expected: bool,
    base: float = 0.003142,
) -> dict[str, Any]:
    return {
        "name": name,
        "values": [base] * total_steps,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "flow_through_steps": flow_through_steps,
        "expected_stationary": expected,
    }


def build_cases() -> list[dict[str, Any]]:
    """Build the 13-case X54 corpus, including both repaired defects."""
    base = 0.003142
    cases: list[dict[str, Any]] = []

    cases.append(
        _constant_case(
            "fractional_ftt_false_positive",
            total_steps=101,
            warmup_steps=21,
            flow_through_steps=10.5,
            expected=False,
        )
    )

    amplitude = base * 0.0098 * math.sqrt(31.0) / 1.96
    values = [base] * 20
    pattern = (1.0, -1.0, -1.0, 1.0)
    for block in range(32):
        value = base + amplitude * pattern[block % len(pattern)]
        values.extend([value] * 10)
    cases.append(
        {
            "name": "large_dof_normal_approx_false_positive",
            "values": values,
            "total_steps": 340,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": False,
        }
    )

    cases.append(
        _constant_case(
            "integer_ftt_positive_control",
            total_steps=220,
            warmup_steps=20,
            flow_through_steps=10.0,
            expected=True,
        )
    )
    cases.append(
        _constant_case(
            "seven_blocks_boundary",
            total_steps=90,
            warmup_steps=20,
            flow_through_steps=10.0,
            expected=False,
        )
    )
    cases.append(
        _constant_case(
            "eight_blocks_boundary",
            total_steps=100,
            warmup_steps=20,
            flow_through_steps=10.0,
            expected=True,
        )
    )
    cases.append(
        _constant_case(
            "warmup_below_2ftt",
            total_steps=120,
            warmup_steps=19,
            flow_through_steps=10.0,
            expected=False,
        )
    )
    cases.append(
        _constant_case(
            "window_below_20pct",
            total_steps=500,
            warmup_steps=401,
            flow_through_steps=10.0,
            expected=False,
        )
    )
    cases.append(
        _constant_case(
            "window_exact_20pct",
            total_steps=500,
            warmup_steps=400,
            flow_through_steps=10.0,
            expected=True,
        )
    )

    values = [base] * 20
    for block in range(28):
        value = base * (0.98 if block < 14 else 1.02)
        values.extend([value] * 10)
    cases.append(
        {
            "name": "half_window_drift",
            "values": values,
            "total_steps": 300,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": False,
        }
    )

    values = [base] * 20
    for index in range(280):
        values.append(base * (1.0 + 0.0001 * index))
    cases.append(
        {
            "name": "second_half_trend",
            "values": values,
            "total_steps": 300,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": False,
        }
    )

    values = [base] * 20
    for block in range(20):
        value = base + 0.04 * base if block % 2 == 0 else base - 0.04 * base
        values.extend([value] * 10)
    cases.append(
        {
            "name": "integer_ftt_ci_failure",
            "values": values,
            "total_steps": 220,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": False,
        }
    )

    cases.append(
        _constant_case(
            "fractional_ftt_positive_control",
            total_steps=300,
            warmup_steps=21,
            flow_through_steps=10.5,
            expected=True,
        )
    )

    values = [base] * 20
    for _ in range(32):
        values.extend([base] * 10)
    cases.append(
        {
            "name": "large_dof_positive_control",
            "values": values,
            "total_steps": 340,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": True,
        }
    )
    return cases


def _case_result(case: dict[str, Any]) -> dict[str, Any]:
    return assess_stationarity(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )


def _x53_result(case: dict[str, Any], target: Any) -> dict[str, Any]:
    result = target.assess_stationarity(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    fields = (
        "stationary",
        "n_ftt_blocks",
        "ftt_block_size_steps",
        "ci95_pct_ftt_blocks",
        "half_mean_drift_pct",
        "trend_pct",
        "warmup_ftt",
        "window_fraction",
        "reasons",
    )
    return {field: result.get(field) for field in fields}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _case_digest(case: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(case["values"]).encode("utf-8")).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _numeric_relative_difference(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return 0.0 if left is None and right is None else None
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left == right else math.inf
    return abs(float(left) - float(right)) / max(abs(float(right)), 1.0e-30)


def audit_benchmark() -> dict[str, Any]:
    """Recompute all archived benchmark series and compare shared X46 fields."""
    x46 = json.loads(X46_EVIDENCE.read_text(encoding="utf-8"))
    paths = sorted(SOLVER_RUNS_DIR.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no solver runs found under {SOLVER_RUNS_DIR}")
    runs: dict[str, Any] = {}
    comparisons: list[dict[str, Any]] = []
    for path in paths:
        blob = json.loads(path.read_text(encoding="utf-8"))
        meta = blob.get("benchmark_meta", {})
        config = blob.get("configuration", {})
        run_id = str(meta.get("run_id", path.stem))
        series = blob.get("ct_time_series", [])
        steps = [int(row["step"]) for row in series]
        if steps != list(range(1, len(series) + 1)):
            raise ValueError(f"{run_id}: ct_time_series steps must be dense and one-based")
        total_steps = int(meta.get("total_steps", meta.get("steps", len(series))))
        if total_steps != len(series):
            raise ValueError(f"{run_id}: total_steps does not match series length")
        warmup_steps = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
        nx = float(meta["grid_shape"][0])
        lattice_speed = float(config["lattice_speed"])
        if lattice_speed <= 0.0:
            raise ValueError(f"{run_id}: lattice_speed must be positive")
        flow_through_steps = nx / lattice_speed
        values = [float(row["ct_cv"]) for row in series]
        result = assess_stationarity(
            values,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=flow_through_steps,
        )
        reference = x46["runs"][run_id]
        field_pairs = (
            ("stationary", "stationary"),
            ("n_ftt_blocks", "n_complete_ftt_blocks"),
            ("ci95_pct_ftt_blocks", "ci95_pct_ftt_blocks"),
            ("half_mean_drift_pct", "half_mean_drift_pct"),
            ("trend_pct", "trend_pct"),
            ("warmup_ftt", "warmup_ftt"),
            ("window_fraction", "window_fraction"),
        )
        row_comparisons: dict[str, Any] = {}
        for x46_key, x59_key in field_pairs:
            difference = _numeric_relative_difference(result[x59_key], reference[x46_key])
            row_comparisons[x46_key] = {
                "x46": reference[x46_key],
                "x59": result[x59_key],
                "relative_difference": difference,
            }
        comparisons.append(
            {
                "run_id": run_id,
                "source_path": _relative(path),
                "source_sha256": _sha256_file(path),
                "series_sha256": hashlib.sha256(_canonical(values).encode("utf-8")).hexdigest(),
                "flow_through_steps": flow_through_steps,
                "result": result,
                "x46_comparison": row_comparisons,
                "classification_agrees": result["stationary"] == reference["stationary"],
            }
        )
        runs[run_id] = {
            "source_path": _relative(path),
            "source_sha256": _sha256_file(path),
            "series_sha256": comparisons[-1]["series_sha256"],
            "flow_through_steps": flow_through_steps,
            "result": result,
            "x46_classification": reference["stationary"],
            "classification_agrees": result["stationary"] == reference["stationary"],
        }
    numeric_differences = [
        item["relative_difference"]
        for row in comparisons
        for item in row["x46_comparison"].values()
        if item["relative_difference"] is not None
    ]
    return {
        "n_runs": len(runs),
        "n_stationary": sum(bool(row["result"]["stationary"]) for row in runs.values()),
        "n_not_stationary": sum(not bool(row["result"]["stationary"]) for row in runs.values()),
        "n_classification_agreements": sum(bool(row["classification_agrees"]) for row in runs.values()),
        "max_shared_numeric_relative_difference": max(numeric_differences, default=0.0),
        "runs": runs,
        "comparisons": comparisons,
    }


def build_payload() -> dict[str, Any]:
    """Build deterministic synthetic and archived-series evidence."""
    target = importlib.import_module("tools.suboff_accuracy.x53_stationarity_audit")
    target_path = Path(target.__file__)
    case_rows: list[dict[str, Any]] = []
    for case in build_cases():
        result = _case_result(case)
        old = _x53_result(case, target)
        case_rows.append(
            {
                "name": case["name"],
                "total_steps": case["total_steps"],
                "warmup_steps": case["warmup_steps"],
                "flow_through_steps": case["flow_through_steps"],
                "expected_stationary": case["expected_stationary"],
                "values_sha256": _case_digest(case),
                "x53": old,
                "x59": result,
                "x59_matches_expected": result["stationary"] == case["expected_stationary"],
                "x53_false_positive": bool(old["stationary"] and not case["expected_stationary"]),
                "repaired_x53_false_positive": bool(
                    old["stationary"] and not result["stationary"]
                ),
            }
        )
    benchmark = audit_benchmark()
    n_matches = sum(row["x59_matches_expected"] for row in case_rows)
    n_false_positives = sum(row["x53_false_positive"] for row in case_rows)
    n_repaired = sum(row["repaired_x53_false_positive"] for row in case_rows)
    return {
        "schema": "suboff-accuracy/x59/exact-stationarity-gate/v1",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "synthetic_cases": len(case_rows),
            "archived_runs": benchmark["n_runs"],
            "x59_source_sha256": _sha256_file(Path(__file__)),
            "x53_source_sha256": _sha256_file(target_path),
            "x46_evidence_sha256": _sha256_file(X46_EVIDENCE),
        },
        "summary": {
            "n_cases": len(case_rows),
            "n_x59_matches_expected": n_matches,
            "n_x53_false_positives": n_false_positives,
            "n_repaired_x53_false_positives": n_repaired,
            "n_archived_runs": benchmark["n_runs"],
            "n_archived_stationary": benchmark["n_stationary"],
            "n_archived_not_stationary": benchmark["n_not_stationary"],
            "n_archived_classification_agreements": benchmark["n_classification_agreements"],
            "max_shared_numeric_relative_difference": benchmark[
                "max_shared_numeric_relative_difference"
            ],
        },
        "synthetic_cases": case_rows,
        "benchmark": benchmark,
        "findings": [
            {
                "id": "X59-F1",
                "severity": "high",
                "status": "fixed",
                "claim": "Fractional FTT values are counted without truncation.",
                "evidence_case": "fractional_ftt_false_positive",
            },
            {
                "id": "X59-F2",
                "severity": "high",
                "status": "fixed",
                "claim": "Student-t critical values are used for every block count.",
                "evidence_case": "large_dof_normal_approx_false_positive",
            },
        ],
        "disposition": "pending_independent_review",
        "limitations": [
            "No flow-solver step or physical C_T accuracy claim is made.",
            "The fractional-FTT discrete boundary convention is explicit but remains a protocol interpretation.",
            "The archived comparison validates implementation agreement, not experimental accuracy.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    case_rows = {row["name"]: row for row in payload["synthetic_cases"]}
    fractional = case_rows["fractional_ftt_false_positive"]["x59"]
    large_dof = case_rows["large_dof_normal_approx_false_positive"]["x59"]
    lines = [
        "# X59 - exact fail-closed SUBOFF stationarity gate",
        "",
        "## Scope and method",
        "",
        "X59 repairs the two X54 findings without modifying existing files. It counts only complete, untruncated flow-through-time blocks, maps fractional boundaries explicitly, and uses the Student-t 97.5% quantile for every block count. The audit replays 13 deterministic synthetic cases and recomputes four archived `ct_cv` series; it runs no solver steps and requests no remote compute.",
        "",
        "## Synthetic regression",
        "",
        "| case | expected | X53 | X59 | complete FTT blocks | X59 CI95 % | repaired |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["synthetic_cases"]:
        lines.append(
            "| {name} | {expected} | {x53} | {x59} | {blocks} | {ci} | {repaired} |".format(
                name=row["name"],
                expected=row["expected_stationary"],
                x53=row["x53"]["stationary"],
                x59=row["x59"]["stationary"],
                blocks=row["x59"]["n_complete_ftt_blocks"],
                ci="null" if row["x59"]["ci95_pct_ftt_blocks"] is None else f"{row['x59']['ci95_pct_ftt_blocks']:.12g}",
                repaired=row["repaired_x53_false_positive"],
            )
        )
    lines.extend(
        [
            "",
            f"X59 expectation matches: **{summary['n_x59_matches_expected']}/{summary['n_cases']}**.",
            f"X53 false positives reproduced: **{summary['n_x53_false_positives']}**; repaired by X59: **{summary['n_repaired_x53_false_positives']}**.",
            "",
            "## Repaired counterexamples",
            "",
            f"- **X59-F1**: `flow_through_steps=10.5` with 80 post-warm-up samples has exactly **{fractional['n_complete_ftt_blocks']}** complete blocks; X53 truncates to 10 and reports 8. X59 returns `{fractional['stationarity_verdict']}`.",
            f"- **X59-F2**: the 32-block counterexample has exact Student-t CI95 **{large_dof['ci95_pct_ftt_blocks']:.17g}%**, versus the normal approximation **{large_dof['ci95_pct_normal_approx']:.17g}%**. X59 returns `{large_dof['stationarity_verdict']}`.",
            "",
            "## Archived benchmark cross-check",
            "",
            "| run | X46 stationary | X59 stationary | complete FTT blocks | classification agrees |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for run_id, row in payload["benchmark"]["runs"].items():
        lines.append(
            f"| {run_id} | {row['x46_classification']} | {row['result']['stationary']} | {row['result']['n_complete_ftt_blocks']} | {row['classification_agrees']} |"
        )
    lines.extend(
        [
            "",
            f"Archived classification agreements: **{summary['n_archived_classification_agreements']}/{summary['n_archived_runs']}**; stationary: **{summary['n_archived_stationary']}**; not stationary: **{summary['n_archived_not_stationary']}**.",
            f"Maximum shared numeric relative difference from X46: **{summary['max_shared_numeric_relative_difference']:.12g}**.",
            "",
            "## Interpretation and limits",
            "",
            "The two repaired cases are blocking correctness fixes for any general reuse of X53. The four archived series remain未定常 because their post-warm-up windows contain no complete flow-through block. This is an implementation and provenance result only; it does not establish physical C_T accuracy or grid convergence.",
            "",
            "## Disposition",
            "",
            "**pending independent review**. The corrected gate is fail-closed on the registered corpus and reproduces the archived classifications. The executor does not self-approve.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path, md_out: Path) -> bool:
    try:
        saved = json.loads(out.read_text(encoding="utf-8"))
        expected = build_payload()
        return saved == expected and md_out.read_text(encoding="utf-8") == render_markdown(expected)
    except (OSError, ValueError, KeyError):
        return False


def selftest() -> bool:
    cases = build_cases()
    ok = all(_case_result(case)["stationary"] == case["expected_stationary"] for case in cases)
    benchmark = audit_benchmark()
    ok = ok and benchmark["n_classification_agreements"] == benchmark["n_runs"]
    return bool(ok)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="run deterministic checks only")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD, help="output Markdown path")
    parser.add_argument("--check", action="store_true", help="verify saved evidence exactly")
    args = parser.parse_args(argv)

    if args.selftest:
        if not selftest():
            print("SELFTEST FAIL")
            return 1
        print("SELFTEST PASS")
        return 0
    if args.check:
        if not check_evidence(args.out, args.md_out):
            print("CHECK FAIL")
            return 1
        print("CHECK PASS")
        return 0
    payload = build_payload()
    write_evidence(payload, args.out, args.md_out)
    print(f"WROTE {args.out}")
    print(f"WROTE {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
