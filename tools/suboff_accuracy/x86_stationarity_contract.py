#!/usr/bin/env python3
"""X86 - adversarial protocol-contract audit of the X59 stationarity gate.

The strict path in this module is intentionally separate from X59.  It rejects
non-protocol parameter overrides and non-real C_T samples, and it counts
complete flow-through blocks from the decimal representation of the supplied
flow-through time without an absolute boundary tolerance.  X59 is executed as
the audit target, not modified.

Usage:
    PYTHONPATH=. python3 tools/suboff_accuracy/x86_stationarity_contract.py
    PYTHONPATH=. python3 tools/suboff_accuracy/x86_stationarity_contract.py --check
    PYTHONPATH=. python3 tools/suboff_accuracy/x86_stationarity_contract.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import numbers
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
X59_PATH = Path(__file__).with_name("x59_stationarity_gate.py")
X46_EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X46_bench_stationarity.json"
X86_PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X86_prereg.json"
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X86_stationarity_contract.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X86_stationarity_contract.md"

PROTOCOL_DEFAULTS: dict[str, float | int] = {
    "ci_threshold_pct": 1.0,
    "half_window_diff_threshold_pct": 2.0,
    "trend_threshold_pct": 1.0,
    "min_blocks": 8,
    "min_window_fraction": 0.20,
}


def _load_x59() -> Any:
    spec = importlib.util.spec_from_file_location("_x86_x59_audit_target", X59_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the X59 audit target")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


X59 = _load_x59()


class StationarityContractError(ValueError):
    """Raised when an input cannot be interpreted under the frozen protocol."""


def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _is_integral(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else math.nan


def _scale(values: Sequence[float]) -> float:
    value = abs(_mean(values))
    return value if value > 1.0e-30 else 1.0e-30


def _validate_protocol_parameters(
    *,
    ci_threshold_pct: Any,
    half_window_diff_threshold_pct: Any,
    trend_threshold_pct: Any,
    min_blocks: Any,
    min_window_fraction: Any,
) -> None:
    for name, value in (
        ("ci_threshold_pct", ci_threshold_pct),
        ("half_window_diff_threshold_pct", half_window_diff_threshold_pct),
        ("trend_threshold_pct", trend_threshold_pct),
        ("min_window_fraction", min_window_fraction),
    ):
        default = float(PROTOCOL_DEFAULTS[name])
        if not _is_real(value) or not math.isfinite(float(value)) or float(value) != default:
            raise StationarityContractError(
                f"{name} must equal the frozen protocol value {default!r}"
            )
    if not _is_integral(min_blocks) or int(min_blocks) != int(PROTOCOL_DEFAULTS["min_blocks"]):
        raise StationarityContractError("min_blocks must equal the frozen protocol value 8")


def _decimal_ftt(flow_through_steps: float) -> Decimal:
    return Decimal(str(float(flow_through_steps)))


def _complete_ftt_block_count(n_samples: int, ftt_steps: Decimal) -> int:
    """Count complete blocks exactly for the decimal value supplied by the caller."""
    return int((Decimal(n_samples) / ftt_steps).to_integral_value(rounding=ROUND_FLOOR))


def _ftt_block_bounds(index: int, ftt_steps: Decimal) -> tuple[int, int]:
    start = int((Decimal(index) * ftt_steps).to_integral_value(rounding=ROUND_CEILING))
    end = int((Decimal(index + 1) * ftt_steps).to_integral_value(rounding=ROUND_CEILING))
    return start, end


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
    denominator = math.fsum((index - x_mean) ** 2 for index in range(m))
    if denominator <= 0.0:
        return math.inf
    y_mean = _mean(half)
    slope = math.fsum(
        (index - x_mean) * (value - y_mean) for index, value in enumerate(half)
    ) / denominator
    return abs(slope) * m / _scale(values) * 100.0


def _ci95_from_blocks(block_means: Sequence[float]) -> tuple[float, float, float]:
    n_blocks = len(block_means)
    if n_blocks < 2:
        raise ValueError("at least two block means are required")
    block_mean = _mean(block_means)
    scale = abs(block_mean) if abs(block_mean) > 1.0e-30 else 1.0e-30
    variance = math.fsum((value - block_mean) ** 2 for value in block_means) / (n_blocks - 1)
    standard_error_pct = math.sqrt(variance / n_blocks) / scale * 100.0
    critical = X59.student_t_ppf975(n_blocks - 1)
    return critical * standard_error_pct, critical, standard_error_pct


def assess_stationarity_strict(
    values: Sequence[float],
    *,
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: float,
    ci_threshold_pct: float = PROTOCOL_DEFAULTS["ci_threshold_pct"],
    half_window_diff_threshold_pct: float = PROTOCOL_DEFAULTS[
        "half_window_diff_threshold_pct"
    ],
    trend_threshold_pct: float = PROTOCOL_DEFAULTS["trend_threshold_pct"],
    min_blocks: int = PROTOCOL_DEFAULTS["min_blocks"],
    min_window_fraction: float = PROTOCOL_DEFAULTS["min_window_fraction"],
) -> dict[str, Any]:
    """Assess one C_T series while enforcing the frozen protocol contract."""
    _validate_protocol_parameters(
        ci_threshold_pct=ci_threshold_pct,
        half_window_diff_threshold_pct=half_window_diff_threshold_pct,
        trend_threshold_pct=trend_threshold_pct,
        min_blocks=min_blocks,
        min_window_fraction=min_window_fraction,
    )
    if not _is_integral(total_steps) or int(total_steps) <= 0:
        raise StationarityContractError("total_steps must be a positive integer")
    if not _is_integral(warmup_steps):
        raise StationarityContractError("warmup_steps must be an integer")
    total_steps = int(total_steps)
    warmup_steps = int(warmup_steps)
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise StationarityContractError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    if not _is_real(flow_through_steps) or not math.isfinite(float(flow_through_steps)):
        raise StationarityContractError("flow_through_steps must be a finite real number")
    flow_through_steps = float(flow_through_steps)
    if flow_through_steps < 1.0:
        raise StationarityContractError("flow_through_steps must be at least one step")
    if isinstance(values, (str, bytes)) or np.ma.isMaskedArray(values):
        raise StationarityContractError("values must be an unmasked one-dimensional real sequence")

    array = np.asarray(values)
    if array.ndim != 1:
        raise StationarityContractError("values must be one-dimensional")
    if array.dtype.kind not in "iuf":
        raise StationarityContractError("values must contain real numbers, not booleans or strings")
    if len(array) != total_steps:
        raise StationarityContractError("len(values) must equal total_steps")
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise StationarityContractError("values must all be finite")

    post = [float(value) for value in array[warmup_steps:]]
    n_post = len(post)
    ftt_decimal = _decimal_ftt(flow_through_steps)
    n_complete = _complete_ftt_block_count(n_post, ftt_decimal)
    block_bounds: list[list[int]] = []
    block_means: list[float] = []
    if n_complete >= int(min_blocks):
        for index in range(n_complete):
            start, end = _ftt_block_bounds(index, ftt_decimal)
            if start < 0 or end > n_post or end <= start:
                raise ArithmeticError("invalid discrete FTT block boundary")
            block_bounds.append([start, end])
            block_means.append(_mean(post[start:end]))

    ci95, t_critical, standard_error_pct = (
        _ci95_from_blocks(block_means) if block_means else (None, None, None)
    )
    drift = _half_mean_drift_pct(post) if post else math.inf
    trend = _trend_pct(post) if post else math.inf
    warmup_ftt = warmup_steps / flow_through_steps
    window_fraction = n_post / total_steps
    warmup_ok = warmup_ftt >= 2.0
    window_ok = window_fraction >= float(min_window_fraction)
    split_trend_ok = (
        drift <= float(half_window_diff_threshold_pct)
        and trend <= float(trend_threshold_pct)
    )
    ci_ok = ci95 is not None and ci95 <= float(ci_threshold_pct)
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
    if n_complete < int(min_blocks):
        reasons.append("fewer_than_required_complete_ftt_blocks")
    elif not ci_ok:
        reasons.append("ci95_exceeds_threshold")
    if not finite_metrics:
        reasons.append("nonfinite_metric")

    return {
        "stationary": stationary,
        "stationarity_verdict": "stationary" if stationary else "not_stationary",
        "protocol_contract": "suboff-stationarity/frozen-v1",
        "block_count_method": "decimal-exact-no-absolute-tolerance",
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
        "t_critical_975": t_critical,
        "standard_error_pct": standard_error_pct,
        "post_warmup_mean": _mean(post) if post else None,
        "precondition_warmup_ge_2ftt": warmup_ok,
        "precondition_window_ge_20pct": window_ok,
        "item2_split_half_le_2pct_and_trend_le_1pct": split_trend_ok,
        "item3_ci95_ftt_le_1pct": ci_ok,
        "reasons": reasons,
    }


def build_counterexamples() -> list[dict[str, Any]]:
    base = 0.003142
    alternating = [base * (1.0 + 0.5 * (-1) ** index) for index in range(8)]
    return [
        {
            "finding_id": "X86-F1",
            "defect_class": "protocol_override",
            "name": "weakened_protocol_2blocks_trend200",
            "values": alternating,
            "total_steps": 8,
            "warmup_steps": 4,
            "flow_through_steps": 2.0,
            "x59_kwargs": {
                "min_blocks": 2,
                "ci_threshold_pct": 100.0,
                "half_window_diff_threshold_pct": 100.0,
                "trend_threshold_pct": 1000.0,
            },
            "expected_x86": "rejected",
        },
        {
            "finding_id": "X86-F2",
            "defect_class": "type_coercion",
            "name": "boolean_ct_series",
            "values": [True] * 12,
            "total_steps": 12,
            "warmup_steps": 2,
            "flow_through_steps": 1.0,
            "x59_kwargs": {},
            "expected_x86": "rejected",
        },
        {
            "finding_id": "X86-F2",
            "defect_class": "type_coercion",
            "name": "numeric_string_ct_series",
            "values": ["0.003142"] * 12,
            "total_steps": 12,
            "warmup_steps": 2,
            "flow_through_steps": 1.0,
            "x59_kwargs": {},
            "expected_x86": "rejected",
        },
        {
            "finding_id": "X86-F3",
            "defect_class": "boundary_tolerance",
            "name": "near_integer_ftt_80_samples",
            "values": [base] * 101,
            "total_steps": 101,
            "warmup_steps": 21,
            "flow_through_steps": 10.0000000000001,
            "x59_kwargs": {},
            "expected_x86": "not_stationary",
        },
    ]


def build_invalid_calls() -> list[dict[str, Any]]:
    base = [0.003142] * 12
    return [
        {
            "name": "weakened_min_blocks",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0, "min_blocks": 2},
        },
        {
            "name": "weakened_ci_threshold",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0, "ci_threshold_pct": 100.0},
        },
        {
            "name": "weakened_half_window_threshold",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0, "half_window_diff_threshold_pct": 100.0},
        },
        {
            "name": "weakened_trend_threshold",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0, "trend_threshold_pct": 1000.0},
        },
        {
            "name": "weakened_window_fraction",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0, "min_window_fraction": 0.5},
        },
        {
            "name": "boolean_flow_through_steps",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": True},
        },
        {
            "name": "boolean_ci_threshold",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0, "ci_threshold_pct": True},
        },
        {
            "name": "boolean_window_fraction",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0, "min_window_fraction": True},
        },
        {
            "name": "boolean_values",
            "values": [True] * 12,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0},
        },
        {
            "name": "numeric_string_values",
            "values": ["0.003142"] * 12,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0},
        },
        {
            "name": "complex_values",
            "values": [complex(0.003142, 1.0)] * 12,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0},
        },
        {
            "name": "nonfinite_values",
            "values": [0.003142] * 11 + [math.nan],
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0},
        },
        {
            "name": "boolean_total_steps",
            "values": base,
            "kwargs": {"total_steps": True, "warmup_steps": 2, "flow_through_steps": 1.0},
        },
        {
            "name": "boolean_warmup_steps",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": True, "flow_through_steps": 1.0},
        },
        {
            "name": "string_flow_through_steps",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": "1.0"},
        },
        {
            "name": "string_ci_threshold",
            "values": base,
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0, "ci_threshold_pct": "1.0"},
        },
        {
            "name": "two_dimensional_values",
            "values": [[0.003142, 0.003142], [0.003142, 0.003142]],
            "kwargs": {"total_steps": 4, "warmup_steps": 0, "flow_through_steps": 1.0},
        },
        {
            "name": "masked_values",
            "values": np.ma.array(base, mask=[False] * 11 + [True]),
            "kwargs": {"total_steps": 12, "warmup_steps": 2, "flow_through_steps": 1.0},
        },
    ]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _numeric_relative_difference(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return 0.0 if left is None and right is None else None
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left == right else math.inf
    difference = abs(float(left) - float(right))
    # Treat only machine-roundoff at zero as agreement; do not let a 1e-14
    # residual turn into a 100% relative difference in the summary.
    if difference <= 1.0e-12:
        return 0.0
    return difference / max(abs(float(right)), 1.0e-30)


def _run_target(case: dict[str, Any]) -> dict[str, Any]:
    try:
        result = X59.assess_stationarity(
            case["values"],
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_steps"],
            **case.get("x59_kwargs", {}),
        )
        return {"accepted": True, "result": result, "error_type": None}
    except Exception as exc:  # audit target failures are evidence, not hidden
        return {"accepted": False, "result": None, "error_type": type(exc).__name__}


def _run_strict(case: dict[str, Any]) -> dict[str, Any]:
    try:
        result = assess_stationarity_strict(
            case["values"],
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_steps"],
            **case.get("x59_kwargs", {}),
        )
        return {"accepted": True, "result": result, "error_type": None}
    except Exception as exc:
        return {"accepted": False, "result": None, "error_type": type(exc).__name__}


def audit_baseline_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in X59.build_cases():
        target = _run_target(case)
        strict = _run_strict(case)
        if not target["accepted"] or not strict["accepted"]:
            raise ArithmeticError(f"baseline case failed to execute: {case['name']}")
        rows.append(
            {
                "name": case["name"],
                "expected_stationary": bool(case["expected_stationary"]),
                "x59": target["result"],
                "x86": strict["result"],
                "x59_matches_expected": target["result"]["stationary"] == case["expected_stationary"],
                "x86_matches_expected": strict["result"]["stationary"] == case["expected_stationary"],
                "classification_agrees": target["result"]["stationary"] == strict["result"]["stationary"],
                "max_numeric_relative_difference": max(
                    _numeric_relative_difference(strict["result"][key], target["result"][key])
                    for key in (
                        "n_complete_ftt_blocks",
                        "ci95_pct_ftt_blocks",
                        "half_mean_drift_pct",
                        "trend_pct",
                        "warmup_ftt",
                        "window_fraction",
                    )
                ),
            }
        )
    return rows


def audit_counterexamples() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in build_counterexamples():
        target = _run_target(case)
        strict = _run_strict(case)
        if case["expected_x86"] == "rejected":
            x86_ok = not strict["accepted"]
        else:
            x86_ok = strict["accepted"] and strict["result"]["stationary"] is False
        target_false_pass = bool(
            target["accepted"] and target["result"]["stationary"] is True
        )
        rows.append(
            {
                "finding_id": case["finding_id"],
                "defect_class": case["defect_class"],
                "name": case["name"],
                "total_steps": case["total_steps"],
                "warmup_steps": case["warmup_steps"],
                "flow_through_steps": case["flow_through_steps"],
                "x59_kwargs": case.get("x59_kwargs", {}),
                "expected_x86": case["expected_x86"],
                "x59": target,
                "x86": strict,
                "x59_false_pass": target_false_pass,
                "x86_contract_holds": x86_ok,
            }
        )
    return rows


def audit_invalid_calls() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in build_invalid_calls():
        target = _run_target(case)
        strict = _run_strict(case)
        rows.append(
            {
                "name": case["name"],
                "x59_accepted": target["accepted"],
                "x59_error_type": target["error_type"],
                "x86_accepted": strict["accepted"],
                "x86_error_type": strict["error_type"],
                "x86_rejected": not strict["accepted"],
            }
        )
    return rows


def audit_archived() -> dict[str, Any]:
    x46 = json.loads(X46_EVIDENCE.read_text(encoding="utf-8"))
    paths = sorted(SOLVER_RUNS_DIR.glob("*.json"))
    if not paths:
        raise FileNotFoundError("no archived solver runs found")
    runs: dict[str, Any] = {}
    for path in paths:
        blob = json.loads(path.read_text(encoding="utf-8"))
        meta = blob.get("benchmark_meta", {})
        config = blob.get("configuration", {})
        run_id = str(meta.get("run_id", path.stem))
        series = blob.get("ct_time_series", [])
        steps = [int(row["step"]) for row in series]
        if steps != list(range(1, len(series) + 1)):
            raise ValueError(f"{run_id}: steps must be dense and one-based")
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
        target = X59.assess_stationarity(
            values,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=flow_through_steps,
        )
        strict = assess_stationarity_strict(
            values,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=flow_through_steps,
        )
        reference = bool(x46["runs"][run_id]["stationary"])
        runs[run_id] = {
            "source_path": _relative(path),
            "source_sha256": _sha256_file(path),
            "series_sha256": hashlib.sha256(_canonical(values).encode("utf-8")).hexdigest(),
            "flow_through_steps": flow_through_steps,
            "x46_classification": reference,
            "x59": target,
            "x86": strict,
            "x59_x86_classification_agrees": target["stationary"] == strict["stationary"],
            "x86_x46_classification_agrees": strict["stationary"] == reference,
        }
    return {
        "n_runs": len(runs),
        "n_stationary": sum(row["x86"]["stationary"] for row in runs.values()),
        "n_not_stationary": sum(not row["x86"]["stationary"] for row in runs.values()),
        "n_x59_x86_classification_agreements": sum(
            row["x59_x86_classification_agrees"] for row in runs.values()
        ),
        "n_x86_x46_classification_agreements": sum(
            row["x86_x46_classification_agrees"] for row in runs.values()
        ),
        "runs": runs,
    }


def build_payload() -> dict[str, Any]:
    baseline = audit_baseline_cases()
    counterexamples = audit_counterexamples()
    invalid = audit_invalid_calls()
    archived = audit_archived()
    defect_classes = sorted({row["defect_class"] for row in counterexamples if row["x59_false_pass"]})
    numeric_differences = [
        row["max_numeric_relative_difference"]
        for row in baseline
        if row["max_numeric_relative_difference"] is not None
    ]
    return {
        "schema": "suboff-accuracy/x86/stationarity-contract-audit/v1",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "baseline_cases": len(baseline),
            "counterexamples": len(counterexamples),
            "invalid_calls": len(invalid),
            "archived_runs": archived["n_runs"],
            "x86_source_sha256": _sha256_file(Path(__file__)),
            "x59_source_sha256": _sha256_file(X59_PATH),
            "x46_evidence_sha256": _sha256_file(X46_EVIDENCE),
            "prereg_sha256": _sha256_file(X86_PREREG),
        },
        "summary": {
            "n_baseline_cases": len(baseline),
            "n_x59_baseline_matches": sum(row["x59_matches_expected"] for row in baseline),
            "n_x86_baseline_matches": sum(row["x86_matches_expected"] for row in baseline),
            "n_baseline_classification_agreements": sum(
                row["classification_agrees"] for row in baseline
            ),
            "max_baseline_numeric_relative_difference": max(numeric_differences, default=0.0),
            "n_counterexamples": len(counterexamples),
            "n_x59_false_passes": sum(row["x59_false_pass"] for row in counterexamples),
            "n_defect_classes_reproduced": len(defect_classes),
            "defect_classes_reproduced": defect_classes,
            "n_x86_counterexample_contract_holds": sum(
                row["x86_contract_holds"] for row in counterexamples
            ),
            "n_invalid_calls": len(invalid),
            "n_x86_invalid_rejections": sum(row["x86_rejected"] for row in invalid),
            "n_x86_invalid_false_accepts": sum(not row["x86_rejected"] for row in invalid),
            "n_archived_runs": archived["n_runs"],
            "n_archived_x59_x86_agreements": archived["n_x59_x86_classification_agreements"],
            "n_archived_x86_x46_agreements": archived["n_x86_x46_classification_agreements"],
        },
        "baseline_cases": baseline,
        "counterexamples": counterexamples,
        "invalid_calls": invalid,
        "archived": archived,
        "findings": [
            {
                "id": "X86-F1",
                "severity": "high",
                "likelihood": "high when callers expose or forward the optional parameters",
                "affected_scope": "any downstream consumer of the protocol-named boolean fields",
                "title": "Protocol overrides can pass while protocol-named boolean fields still report true",
                "evidence": "2 complete blocks and 200% trend yield X59 stationary=true when min_blocks and thresholds are weakened; item2 still reports the frozen 2%/1% contract as true.",
                "remediation": "Reject non-default protocol parameters in any frozen-protocol gate, or rename and bind every output field to the actual thresholds.",
            },
            {
                "id": "X86-F2",
                "severity": "high",
                "likelihood": "medium for untyped JSON, CSV, or configuration ingestion",
                "affected_scope": "any C_T series loaded from an external text or object source",
                "title": "Boolean and numeric-string C_T series are coerced and reported stationary",
                "evidence": "X59 accepts 12 boolean samples and 12 numeric-string samples as stationary; both are non-real C_T evidence.",
                "remediation": "Require a one-dimensional real numeric dtype and reject booleans, strings, complex values, masked values, and non-finite samples before conversion.",
            },
            {
                "id": "X86-F3",
                "severity": "medium",
                "likelihood": "low; requires an FTT within the absolute tolerance of a block boundary",
                "affected_scope": "near-boundary FTT values only, but the effect changes the frozen 8-block gate",
                "title": "Absolute block-count tolerance can invent an eighth complete FTT block",
                "evidence": "For FTT=10.0000000000001 and 80 post-warm-up samples, exact decimal floor is 7; X59 reports 8 and stationary=true.",
                "remediation": "Use an exact decimal or rational boundary rule and disclose the discrete mapping; do not use an absolute tolerance that can change the block count.",
            },
        ],
        "disposition": "request_changes_to_x59_before_production_use; x86_pending_independent_review",
        "limitations": [
            "No flow-solver step, physical C_T accuracy, grid-convergence, or experimental comparison is claimed.",
            "The Student-t quantile is reused from X59 after consistency checks; this audit targets the protocol contract and boundary semantics, not a new special-function implementation.",
            "The decimal boundary rule is an explicit fail-closed interpretation of the supplied floating-point value.",
            "Same-agent implementation and execution; independent review remains pending.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X86 - X59 stationarity protocol-contract audit",
        "",
        "## Scope and method",
        "",
        "X86 executes X59 as an unchanged audit target and compares it with a separate strict contract path. The strict path rejects non-protocol parameter overrides and non-real samples, and counts complete flow-through blocks from the decimal value supplied by the caller without an absolute boundary tolerance. The audit replays the 13 X59 synthetic cases, four archived benchmark series, four targeted counterexamples, and an invalid-call battery. It runs no solver steps and requests no remote compute.",
        "",
        "## Baseline reproduction",
        "",
        f"- X59 expectation matches: **{summary['n_x59_baseline_matches']}/{summary['n_baseline_cases']}**.",
        f"- X86 expectation matches: **{summary['n_x86_baseline_matches']}/{summary['n_baseline_cases']}**.",
        f"- X59/X86 classification agreements: **{summary['n_baseline_classification_agreements']}/{summary['n_baseline_cases']}**.",
        f"- Maximum shared numeric relative difference: **{summary['max_baseline_numeric_relative_difference']:.12g}**.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in payload["findings"]:
        lines.extend(
            [
                f"### {finding['id']} - {finding['severity']}: {finding['title']}",
                "",
                f"Likelihood: {finding['likelihood']}. Affected scope: {finding['affected_scope']}.",
                "",
                finding["evidence"],
                "",
                f"Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Counterexample evidence",
            "",
            "| finding | case | X59 stationary | X59 blocks | X86 result | contract holds |",
            "|---|---|---:|---:|---|---:|",
        ]
    )
    for row in payload["counterexamples"]:
        x59_stationary = row["x59"]["result"]["stationary"] if row["x59"]["accepted"] else "error"
        x59_blocks = (
            row["x59"]["result"]["n_complete_ftt_blocks"] if row["x59"]["accepted"] else "null"
        )
        x86_result = (
            row["x86"]["result"]["stationarity_verdict"]
            if row["x86"]["accepted"]
            else f"rejected:{row['x86']['error_type']}"
        )
        lines.append(
            f"| {row['finding_id']} | {row['name']} | {x59_stationary} | {x59_blocks} | {x86_result} | {row['x86_contract_holds']} |"
        )
    lines.extend(
        [
            "",
            f"X59 false passes reproduced: **{summary['n_x59_false_passes']}/{summary['n_counterexamples']}** across **{summary['n_defect_classes_reproduced']}** defect classes.",
            f"X86 invalid-call rejections: **{summary['n_x86_invalid_rejections']}/{summary['n_invalid_calls']}**; false accepts: **{summary['n_x86_invalid_false_accepts']}**.",
            "",
            "## Archived benchmark cross-check",
            "",
            f"- X59/X86 classification agreements: **{summary['n_archived_x59_x86_agreements']}/{summary['n_archived_runs']}**.",
            f"- X86/X46 classification agreements: **{summary['n_archived_x86_x46_agreements']}/{summary['n_archived_runs']}**.",
            f"- Strict stationary: **{payload['archived']['n_stationary']}**; not stationary: **{payload['archived']['n_not_stationary']}**.",
            "",
            "## Interpretation and limits",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in payload["limitations"])
    lines.extend(
        [
            "",
            f"Disposition: **{payload['disposition']}**.",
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
        fresh = build_payload()
        if _canonical(saved) != _canonical(fresh):
            return False
        if md_out.read_text(encoding="utf-8") != render_markdown(fresh):
            return False
        summary = fresh["summary"]
        if summary["n_x86_baseline_matches"] != summary["n_baseline_cases"]:
            return False
        if summary["n_baseline_classification_agreements"] != summary["n_baseline_cases"]:
            return False
        if summary["n_x86_invalid_rejections"] != summary["n_invalid_calls"]:
            return False
        if summary["n_x86_invalid_false_accepts"] != 0:
            return False
        if summary["n_x86_counterexample_contract_holds"] != summary["n_counterexamples"]:
            return False
        if summary["n_archived_x59_x86_agreements"] != summary["n_archived_runs"]:
            return False
        if summary["n_archived_x86_x46_agreements"] != summary["n_archived_runs"]:
            return False
        return True
    except Exception:
        return False


def selftest() -> bool:
    payload = build_payload()
    summary = payload["summary"]
    ok = (
        summary["n_x86_baseline_matches"] == summary["n_baseline_cases"]
        and summary["n_baseline_classification_agreements"] == summary["n_baseline_cases"]
        and summary["n_x86_invalid_rejections"] == summary["n_invalid_calls"]
        and summary["n_x86_invalid_false_accepts"] == 0
        and summary["n_x86_counterexample_contract_holds"] == summary["n_counterexamples"]
        and summary["n_archived_x59_x86_agreements"] == summary["n_archived_runs"]
        and summary["n_archived_x86_x46_agreements"] == summary["n_archived_runs"]
    )
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return ok


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        return 0 if selftest() else 1
    if args.check:
        ok = check_evidence(args.out, args.md_out)
        print("CHECK PASS" if ok else "CHECK FAIL")
        return 0 if ok else 1
    payload = build_payload()
    write_evidence(payload, args.out, args.md_out)
    print(f"WROTE {args.out}")
    print(f"WROTE {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
