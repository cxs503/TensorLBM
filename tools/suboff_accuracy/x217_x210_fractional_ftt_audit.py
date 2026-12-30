#!/usr/bin/env python3
"""X217 adversarial audit of X210 fractional-FTT stationarity partitioning.

The audit replays twelve predeclared deterministic cases against X210, X59,
and a minimal repair that keeps X210's statistical formulas but replaces the
rounded CI95 block size with exact, untruncated flow-through boundaries.

No solver steps, remote jobs, or physical resistance claims are made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import numbers
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from tools.suboff_accuracy import x210_stationarity_input_audit as x210
from tools.suboff_accuracy import x59_stationarity_gate as x59

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X217_x210_fractional_ftt_audit.json"
OUT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X217_x210_fractional_ftt_audit.md"
TARGET_COMMIT = "cef72cc386bc1776591226d97ddaa81d1729ceb2"
PREREG_CREATED_AT = "2026-12-30T17:12:33.532463+00:00"
TARGET_SOURCE_SHA256 = {
    "tools/suboff_accuracy/x210_stationarity_input_audit.py": "3b19edf656c388386b1f2181736bd10445300884989f13389d24c0d62934b061",
    "tools/suboff_accuracy/x201_x06_stationarity_fix.py": "4832ff36de4d3ce351b32b42d6fbf02d92a57da6bfbb7c1ff45c7096beba6983",
    "tools/suboff_accuracy/x59_stationarity_gate.py": "e207e9d220cbeb4f2aa8a118f3e90d53eb8100f622e6887e723df40f8aaa027b",
    "tools/suboff_accuracy/x210_test_stationarity_input_audit.py": "05182ffb404a638d11fdc51c4fd229ccdd40176d7984fbe91243a928630d2905",
    "tools/suboff_accuracy/x59_test_stationarity_gate.py": "593033b9aaad95d1c42460d3cccdb1d3b78bc8f93d585c2bf872ba96cd155f84",
}
N_CASES = 12
BASE_CT = 0.003142
PROTOCOL_LIMITS = {
    "ci_threshold_pct": 1.0,
    "half_window_diff_threshold_pct": 2.0,
    "trend_threshold_pct": 1.0,
}


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous or contains a non-finite number."""


def _reject_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant is not allowed: {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise StrictJSONError(f"non-finite JSON number is not allowed: {token}")
    return value


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def load_json_strict(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
        object_pairs_hook=_object_pairs,
    )


def _strict_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            _strict_equal(actual[key], expected[key]) for key in expected
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_equal(a, e) for a, e in zip(actual, expected)
        )
    if isinstance(expected, float):
        return math.isfinite(actual) and actual == expected
    return actual == expected


def _real(name: str, value: Any, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, not bool")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _validated_series(ct_series: Any, total_steps: int) -> np.ndarray:
    if isinstance(ct_series, np.ma.MaskedArray):
        raise ValueError("ct_series must not be a masked array")
    array = np.asarray(ct_series)
    if array.ndim != 1:
        raise ValueError("ct_series must be one-dimensional")
    if array.dtype.kind != "f":
        raise ValueError("ct_series must have a floating dtype")
    if len(array) != total_steps:
        raise ValueError("len(ct_series) must equal total_steps")
    values = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("ct_series must contain only finite values")
    if not np.all(values > 0.0):
        raise ValueError("ct_series must contain only positive values")
    return values


def exact_ftt_blocks(n_samples: int, ftt_steps: float) -> tuple[int, list[list[int]]]:
    """Return complete untruncated FTT blocks using X59's boundary convention."""

    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer")
    ftt = _real("ftt_steps", ftt_steps, positive=True)
    if ftt < 1.0:
        raise ValueError("ftt_steps must be at least one lattice step")
    n_blocks = int(math.floor(n_samples / ftt + 1.0e-12))
    bounds: list[list[int]] = []
    for index in range(n_blocks):
        start = int(math.ceil(index * ftt - 1.0e-12))
        end = int(math.ceil((index + 1) * ftt - 1.0e-12))
        if start < 0 or end <= start or end > n_samples:
            raise ArithmeticError("invalid discrete FTT block boundary")
        bounds.append([start, end])
    return n_blocks, bounds


def _early_result(
    *,
    stationary: bool,
    note: str,
    total_steps: int,
    warmup_steps: int,
    flow_through_time: float,
    dt: float,
    steps_per_ftt: float,
) -> dict[str, Any]:
    return {
        "stationary": stationary,
        "half_window_diff_pct": None,
        "ci95_pct": None,
        "flow_through": round(total_steps * dt / flow_through_time, 4),
        "warmup_steps": warmup_steps,
        "n_blocks": 0,
        "trend_slope": None,
        "note": note,
        "steps_per_ftt": steps_per_ftt,
        "block_bounds": [],
        "block_policy": "exact_untruncated_ftt_boundaries",
    }


def check_stationarity_fractional_strict(
    ct_series: Any,
    total_steps: int,
    warmup_steps: int,
    flow_through_time: float,
    dt: float = 1.0,
    ci_threshold_pct: float = 1.0,
    half_window_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    min_blocks: int = 8,
    min_window_fraction: float = 0.20,
) -> dict[str, Any]:
    """Minimal X210 repair: exact FTT blocks, unchanged split/trend formulas."""

    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer, not bool")
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int):
        raise ValueError("warmup_steps must be an integer, not bool")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")

    ftt = _real("flow_through_time", flow_through_time, positive=True)
    step = _real("dt", dt, positive=True)
    steps_per_ftt = ftt / step
    if not math.isfinite(steps_per_ftt) or steps_per_ftt < 1.0:
        raise ValueError("flow_through_time/dt must be finite and at least one lattice step")

    ci_limit = _real("ci_threshold_pct", ci_threshold_pct, nonnegative=True)
    half_limit = _real(
        "half_window_diff_threshold_pct", half_window_diff_threshold_pct, nonnegative=True
    )
    trend_limit = _real("trend_threshold_pct", trend_threshold_pct, nonnegative=True)
    for name, supplied in (
        ("ci_threshold_pct", ci_limit),
        ("half_window_diff_threshold_pct", half_limit),
        ("trend_threshold_pct", trend_limit),
    ):
        if supplied > PROTOCOL_LIMITS[name]:
            raise ValueError(f"{name} may not exceed frozen protocol limit {PROTOCOL_LIMITS[name]}")
    if isinstance(min_blocks, bool) or not isinstance(min_blocks, int) or min_blocks < 8:
        raise ValueError("min_blocks must be an integer >= 8")
    window = _real("min_window_fraction", min_window_fraction, positive=True)
    if window < 0.20 or window > 1.0:
        raise ValueError("min_window_fraction must be in [0.20, 1.0]")

    values = _validated_series(ct_series, total_steps)
    if warmup_steps < 2.0 * steps_per_ftt:
        return _early_result(
            stationary=False,
            note=(
                f"Warmup {warmup_steps} steps < 2 flow-throughs "
                f"({2.0 * steps_per_ftt} steps)"
            ),
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_time=ftt,
            dt=step,
            steps_per_ftt=steps_per_ftt,
        )

    sample = values[warmup_steps:]
    n_sample = len(sample)
    if n_sample < 2:
        return _early_result(
            stationary=False,
            note="Sample window too short (< 2 steps)",
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_time=ftt,
            dt=step,
            steps_per_ftt=steps_per_ftt,
        )
    if n_sample / total_steps < window:
        return _early_result(
            stationary=False,
            note=(
                f"Sample window {n_sample}/{total_steps} = "
                f"{n_sample / total_steps * 100.0:.1f}% < {window * 100.0:.0f}%"
            ),
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_time=ftt,
            dt=step,
            steps_per_ftt=steps_per_ftt,
        )

    half = n_sample // 2
    first = sample[:half]
    second = sample[half:]
    mean_first = float(np.mean(first))
    mean_second = float(np.mean(second))
    if abs(mean_first) + abs(mean_second) > 1.0e-15:
        half_diff_pct = (
            2.0 * abs(mean_first - mean_second) / (abs(mean_first) + abs(mean_second)) * 100.0
        )
    else:
        half_diff_pct = 0.0

    if len(second) > 1:
        slope = float(np.polyfit(np.arange(len(second)), second, 1)[0])
        trend_pct = abs(slope) * len(second) / (abs(mean_second) + 1.0e-15) * 100.0
    else:
        slope = 0.0
        trend_pct = 0.0

    n_blocks, bounds = exact_ftt_blocks(n_sample, steps_per_ftt)
    if n_blocks >= min_blocks:
        block_means = np.asarray(
            [float(np.mean(sample[start:end])) for start, end in bounds], dtype=np.float64
        )
        mean_ct = float(np.mean(block_means))
        std_ct = float(np.std(block_means, ddof=1))
        critical = float(stats.t.ppf(0.975, n_blocks - 1)) if n_blocks > 1 else 1.96
        ci95 = critical * std_ct / math.sqrt(n_blocks)
        ci95_pct = ci95 / abs(mean_ct) * 100.0 if abs(mean_ct) > 1.0e-15 else 0.0
    else:
        ci95_pct = None

    stationary = bool(
        half_diff_pct <= half_limit
        and trend_pct <= trend_limit
        and ci95_pct is not None
        and ci95_pct <= ci_limit
    )
    notes: list[str] = []
    if half_diff_pct > half_limit:
        notes.append(f"Half-window diff {half_diff_pct:.2f}% > {half_limit}%")
    if trend_pct > trend_limit:
        notes.append(f"Trend {trend_pct:.2f}% > {trend_limit}%")
    if ci95_pct is None:
        notes.append(f"Fewer than {min_blocks} complete FTT blocks (CI95 unavailable)")
    elif ci95_pct > ci_limit:
        notes.append(f"CI95 {ci95_pct:.2f}% > {ci_limit}%")

    return {
        "stationary": stationary,
        "half_window_diff_pct": round(float(half_diff_pct), 4),
        "ci95_pct": round(float(ci95_pct), 4) if ci95_pct is not None else None,
        "flow_through": round(total_steps * step / ftt, 4),
        "warmup_steps": warmup_steps,
        "n_blocks": n_blocks,
        "trend_slope": round(float(slope), 6),
        "note": "; ".join(notes) if notes else "All criteria met",
        "steps_per_ftt": steps_per_ftt,
        "block_bounds": bounds,
        "block_policy": "exact_untruncated_ftt_boundaries",
    }


def _series_hash(values: np.ndarray) -> str:
    return hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()


def build_cases() -> list[dict[str, Any]]:
    specs = [
        ("round_down_10p5_80", 10.5, 80, True, False),
        ("round_down_2p5_16", 2.5, 16, True, False),
        ("round_down_4p5_32", 4.5, 32, True, False),
        ("round_down_6p5_48", 6.5, 48, True, False),
        ("round_down_8p5_64", 8.5, 64, True, False),
        ("round_down_12p5_96", 12.5, 96, True, False),
        ("round_down_14p5_112", 14.5, 112, True, False),
        ("round_up_1p5_15", 1.5, 15, False, True),
        ("round_up_3p5_30", 3.5, 30, False, True),
        ("round_up_5p5_45", 5.5, 45, False, True),
        ("round_up_7p5_60", 7.5, 60, False, True),
        ("round_up_9p5_76", 9.5, 76, False, True),
    ]
    cases: list[dict[str, Any]] = []
    for name, ftt_steps, n_post, predicted_x210, predicted_x59 in specs:
        warmup = int(math.ceil(2.0 * ftt_steps))
        total = warmup + n_post
        values = np.full(total, BASE_CT, dtype=np.float64)
        cases.append(
            {
                "name": name,
                "values": values,
                "total_steps": total,
                "warmup_steps": warmup,
                "flow_through_time": ftt_steps,
                "dt": 1.0,
                "predicted_x210": predicted_x210,
                "predicted_x59": predicted_x59,
                "series_sha256_le_f64": _series_hash(values),
            }
        )
    return cases


def build_legal_controls() -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []

    def add(name: str, values: list[float], warmup: int, ftt: float, expected: bool) -> None:
        array = np.asarray(values, dtype=np.float64)
        controls.append(
            {
                "name": name,
                "values": array,
                "total_steps": len(array),
                "warmup_steps": warmup,
                "flow_through_time": ftt,
                "dt": 1.0,
                "expected_stationary": expected,
                "series_sha256_le_f64": _series_hash(array),
            }
        )

    add("integer_eight_blocks_constant", [BASE_CT] * 100, 20, 10.0, True)
    add("integer_seven_blocks_constant", [BASE_CT] * 90, 20, 10.0, False)
    add("integer_ten_blocks_constant", [BASE_CT] * 120, 20, 10.0, True)
    add(
        "integer_half_window_drift",
        [BASE_CT] * 20 + [BASE_CT * 0.98] * 40 + [BASE_CT * 1.02] * 40,
        20,
        10.0,
        False,
    )
    add(
        "integer_second_half_ramp",
        [BASE_CT] * 20 + [BASE_CT * (1.0 + 0.001 * index) for index in range(80)],
        20,
        10.0,
        False,
    )
    alternating = [BASE_CT] * 20
    for block in range(8):
        value = BASE_CT * (1.04 if block % 2 == 0 else 0.96)
        alternating.extend([value] * 10)
    add("integer_ci95_failure", alternating, 20, 10.0, False)
    return controls


def _outcome(function: Any, values: np.ndarray, case: dict[str, Any], *, x59_api: bool) -> dict[str, Any]:
    kwargs = {
        "total_steps": case["total_steps"],
        "warmup_steps": case["warmup_steps"],
    }
    if x59_api:
        kwargs["flow_through_steps"] = case["flow_through_time"] / case["dt"]
    else:
        kwargs["flow_through_time"] = case["flow_through_time"]
        kwargs["dt"] = case["dt"]
    try:
        result = function(values, **kwargs)
    except Exception as exc:
        return {"status": "raised", "error_type": type(exc).__name__, "message": str(exc)}
    return {
        "status": "returned",
        "stationary": bool(result["stationary"]),
        "n_blocks": int(result["n_complete_ftt_blocks"] if x59_api else result["n_blocks"]),
        "ci95_pct": result["ci95_pct_ftt_blocks"] if x59_api else result["ci95_pct"],
        "block_bounds": result.get("ftt_block_bounds", result.get("block_bounds")),
        "note": result.get("note", result.get("reasons")),
    }


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()


def verify_target_sources() -> None:
    for relative_path, expected in TARGET_SOURCE_SHA256.items():
        actual = _sha256_file(relative_path)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative_path}")


def run_audit() -> dict[str, Any]:
    verify_target_sources()
    case_rows: list[dict[str, Any]] = []
    for case in build_cases():
        values = case["values"]
        old = _outcome(x210.check_stationarity_strict, values, case, x59_api=False)
        reference = _outcome(x59.assess_stationarity, values, case, x59_api=True)
        repaired = _outcome(
            check_stationarity_fractional_strict, values, case, x59_api=False
        )
        n_blocks, bounds = exact_ftt_blocks(
            len(values) - case["warmup_steps"], case["flow_through_time"] / case["dt"]
        )
        case_rows.append(
            {
                "name": case["name"],
                "total_steps": case["total_steps"],
                "warmup_steps": case["warmup_steps"],
                "flow_through_time": case["flow_through_time"],
                "dt": case["dt"],
                "post_warmup_samples": len(values) - case["warmup_steps"],
                "series_sha256_le_f64": case["series_sha256_le_f64"],
                "predicted_x210": case["predicted_x210"],
                "predicted_x59": case["predicted_x59"],
                "x210": old,
                "x59": reference,
                "x217": repaired,
                "independent_exact_block_count": n_blocks,
                "independent_exact_block_bounds": bounds,
                "x210_false_accept": bool(
                    old["status"] == "returned"
                    and reference["status"] == "returned"
                    and old["stationary"]
                    and not reference["stationary"]
                ),
                "x210_false_reject": bool(
                    old["status"] == "returned"
                    and reference["status"] == "returned"
                    and reference["stationary"]
                    and not old["stationary"]
                ),
                "x217_matches_x59": bool(
                    repaired["status"] == "returned"
                    and reference["status"] == "returned"
                    and repaired["stationary"] == reference["stationary"]
                    and repaired["n_blocks"] == reference["n_blocks"]
                ),
            }
        )

    legal_rows: list[dict[str, Any]] = []
    for case in build_legal_controls():
        values = case["values"]
        old = _outcome(x210.check_stationarity_strict, values, case, x59_api=False)
        repaired = _outcome(
            check_stationarity_fractional_strict, values, case, x59_api=False
        )
        legal_rows.append(
            {
                "name": case["name"],
                "total_steps": case["total_steps"],
                "warmup_steps": case["warmup_steps"],
                "flow_through_time": case["flow_through_time"],
                "dt": case["dt"],
                "series_sha256_le_f64": case["series_sha256_le_f64"],
                "expected_stationary": case["expected_stationary"],
                "x210": old,
                "x217": repaired,
                "x217_matches_expected": bool(
                    repaired["status"] == "returned"
                    and repaired["stationary"] == case["expected_stationary"]
                ),
                "x217_matches_x210": bool(
                    repaired["status"] == "returned"
                    and old["status"] == "returned"
                    and repaired["stationary"] == old["stationary"]
                ),
            }
        )

    disagreements = sum(
        row["x210"]["status"] == "returned"
        and row["x59"]["status"] == "returned"
        and row["x210"]["stationary"] != row["x59"]["stationary"]
        for row in case_rows
    )
    false_accepts = sum(row["x210_false_accept"] for row in case_rows)
    false_rejects = sum(row["x210_false_reject"] for row in case_rows)
    repaired_matches = sum(row["x217_matches_x59"] for row in case_rows)
    legal_mismatches = sum(
        not row["x217_matches_expected"] or not row["x217_matches_x210"]
        for row in legal_rows
    )
    summary = {
        "n_cases": len(case_rows),
        "x210_x59_verdict_disagreements": disagreements,
        "x210_false_accepts": false_accepts,
        "x210_false_rejects": false_rejects,
        "x217_x59_verdict_and_block_matches": repaired_matches,
        "x217_false_accepts": sum(
            row["x217"]["status"] == "returned"
            and row["x59"]["status"] == "returned"
            and row["x217"]["stationary"]
            and not row["x59"]["stationary"]
            for row in case_rows
        ),
        "n_legal_controls": len(legal_rows),
        "legal_control_mismatches": legal_mismatches,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    return {
        "schema_version": 1,
        "lane": "X217",
        "target": "X210 fractional-FTT numerical partitioning",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "target_source_sha256": TARGET_SOURCE_SHA256,
        "source_sha256": {
            "tools/suboff_accuracy/x210_stationarity_input_audit.py": _sha256_file(
                "tools/suboff_accuracy/x210_stationarity_input_audit.py"
            ),
            "tools/suboff_accuracy/x201_x06_stationarity_fix.py": _sha256_file(
                "tools/suboff_accuracy/x201_x06_stationarity_fix.py"
            ),
            "tools/suboff_accuracy/x59_stationarity_gate.py": _sha256_file(
                "tools/suboff_accuracy/x59_stationarity_gate.py"
            ),
            "tools/suboff_accuracy/x210_test_stationarity_input_audit.py": _sha256_file(
                "tools/suboff_accuracy/x210_test_stationarity_input_audit.py"
            ),
            "tools/suboff_accuracy/x59_test_stationarity_gate.py": _sha256_file(
                "tools/suboff_accuracy/x59_test_stationarity_gate.py"
            ),
        },
        "summary": summary,
        "cases": case_rows,
        "legal_controls": legal_rows,
        "findings": [
            {
                "id": "F1",
                "severity": "HIGH",
                "title": "X210 rounds fractional steps-per-FTT and falsely accepts incomplete block counts",
                "evidence": (
                    f"{false_accepts}/{len(case_rows)} predeclared round-down cases returned "
                    "stationary=True in X210 while X59 reported fewer than eight complete FTT blocks."
                ),
                "affected_scope": "Any fractional-FTT force history can enter SP1 without the frozen eight-block CI95 precondition.",
                "remediation": "Count and partition complete blocks with untruncated FTT boundaries; never round the block duration.",
            },
            {
                "id": "F2",
                "severity": "MEDIUM",
                "title": "X210 rounding up fractional steps-per-FTT falsely rejects valid histories",
                "evidence": (
                    f"{false_rejects}/{len(case_rows)} predeclared round-up cases returned "
                    "stationary=False in X210 while X59 found at least eight complete FTT blocks."
                ),
                "affected_scope": "Valid stationary evidence can be discarded, increasing confirmation-run cost and biasing evidence selection.",
                "remediation": "Use exact discrete FTT boundaries for both block count and block means.",
            },
            {
                "id": "F3",
                "severity": "INFO",
                "title": "The minimal exact-boundary repair preserves integer-FTT controls",
                "evidence": (
                    f"X217 matched X59 on {repaired_matches}/{len(case_rows)} fractional cases and "
                    f"had {legal_mismatches} mismatches on {len(legal_rows)} integer-FTT legal controls."
                ),
                "affected_scope": "Repair is localized to CI95 block partitioning; split-half and trend formulas remain unchanged.",
                "remediation": "Keep the repair as a new-file proposal pending independent review and integration.",
            },
        ],
        "checks_not_run": [
            "No solver step or physical C_T computation.",
            "No remote or GPU job.",
            "No full-repository test suite.",
            "No different-model independent review.",
            "No filesystem permission, symlink, concurrent-writer, retry, or rollback testing.",
        ],
        "independence_limitations": [
            "The audit was executed by the same worker family as the target implementation.",
            "X59 is an in-repository reference implementation, not an external standard.",
            "The X217 repair is a new-file proposal pending independent review.",
        ],
        "overstated_claims": [
            "This audit establishes a numerical stationarity-gate defect, not physical resistance accuracy.",
            "No engineering-acceptance or experimental-accuracy claim is made.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X210_FRACTIONAL_FTT_PARTITIONING_BEFORE_REUSE",
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X217 — adversarial audit of X210 fractional-FTT partitioning",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic local numerical audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; X59 is an in-repository reference.",
        "",
        "## Result",
        "",
        f"X210 disagreed with X59 on **{summary['x210_x59_verdict_disagreements']}/{summary['n_cases']}** "
        f"predeclared fractional-FTT cases: **{summary['x210_false_accepts']}** false accepts and "
        f"**{summary['x210_false_rejects']}** false rejects. X217 matched X59 verdict and block count on "
        f"**{summary['x217_x59_verdict_and_block_matches']}/{summary['n_cases']}** cases and had "
        f"**{summary['legal_control_mismatches']}** mismatches on **{summary['n_legal_controls']}** integer-FTT legal controls.",
        "",
        "## Method",
        "",
        "Each case uses a constant positive C_T series, so split-half drift and trend are zero and the verdict isolates CI95 block counting. "
        "X210 uses `round(flow_through_time/dt)`; X59 and X217 use untruncated discrete FTT boundaries. "
        "The twelve cases were registered before execution.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in result["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']}: {finding['title']}",
                "",
                f"- Evidence: {finding['evidence']}",
                f"- Affected scope: {finding['affected_scope']}",
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Fractional-FTT evidence",
            "",
            "| Case | FTT steps | post-warmup | X210 blocks/verdict | X59 blocks/verdict | X217 blocks/verdict | X210 error |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in result["cases"]:
        old = row["x210"]
        reference = row["x59"]
        repaired = row["x217"]
        error = "false_accept" if row["x210_false_accept"] else "false_reject" if row["x210_false_reject"] else "none"
        lines.append(
            f"| `{row['name']}` | {row['flow_through_time']} | {row['post_warmup_samples']} | "
            f"{old['n_blocks']}/{old['stationary']} | {reference['n_blocks']}/{reference['stationary']} | "
            f"{repaired['n_blocks']}/{repaired['stationary']} | {error} |"
        )
    lines.extend(
        [
            "",
            "## Integer-FTT legal controls",
            "",
            "| Control | Expected | X210 | X217 | Match |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(
            f"| `{row['name']}` | {row['expected_stationary']} | {row['x210']['stationary']} | "
            f"{row['x217']['stationary']} | {row['x217_matches_expected'] and row['x217_matches_x210']} |"
        )
    lines.extend(["", "## Checks not run", ""])
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**. The X217 repair is a proposal only; no existing file or test assertion was modified.",
            "",
            "This audit does not compute or validate a physical resistance coefficient and does not replace professional review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(result: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_markdown(result), encoding="utf-8")


def validate_evidence(
    json_text: str, markdown_text: str, expected_result: dict[str, Any], expected_markdown: str
) -> dict[str, Any]:
    parsed = load_json_strict(json_text)
    if not _strict_equal(parsed, expected_result):
        raise ValueError("JSON evidence does not exactly match the recomputed result")
    if markdown_text != expected_markdown:
        raise ValueError("Markdown evidence does not exactly match the recomputed rendering")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and strictly compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    summary = result["summary"]
    ok = (
        summary["n_cases"] == N_CASES
        and summary["x210_x59_verdict_disagreements"] >= 6
        and summary["x210_false_accepts"] >= 3
        and summary["x217_x59_verdict_and_block_matches"] == N_CASES
        and summary["x217_false_accepts"] == 0
        and summary["n_legal_controls"] == 6
        and summary["legal_control_mismatches"] == 0
    )
    if args.write:
        write_evidence(result)
    if args.check:
        try:
            validate_evidence(
                OUT_JSON.read_text(encoding="utf-8"),
                OUT_MD.read_text(encoding="utf-8"),
                result,
                _render_markdown(result),
            )
        except Exception as exc:
            print(f"X217 evidence mismatch: {exc}", file=sys.stderr)
            return 1
    if args.selftest or args.write or args.check:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0 if ok else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
