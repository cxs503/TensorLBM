#!/usr/bin/env python3
"""Cross-run throughput regression gate for the CPU GEMM microbenchmark reports.

The microbenchmark in ``benchmarks/t08_cpu_gemm_micro_history/theme_siteadapt_t08_micro.py`` measures one
run.  This gate compares two runs of that benchmark (baseline and candidate)
and answers one question: did any measured route get materially slower?

Design rules, all of them fail-closed:

* every input report is validated independently and the timing summary is
  recomputed from the raw ``samples_ns`` (median, minimum, maximum, GFLOPs,
  control ratios, numerical-gate flags and summary aggregates);
* a comparison is only made when the two reports describe the same workload in
  the same environment (environment block, kernel build flags, threads,
  repeats, warm-up, seed, route set, shapes, availability, output dtype,
  tolerance and route order);
* a route is flagged ``REGRESSED`` only when the predeclared conjunctive
  threshold is met: median ratio above ``--max-ratio``, absolute median
  increase above ``--min-delta-ns`` and non-overlapping sample ranges;
* a side that fails its own numerical gate or duration budget can never pass.

Exit codes: ``0`` PASS, ``1`` REGRESSION, ``2`` INVALID / INCOMPARABLE /
SIDE_FAILED.  The tool is pure standard library and never imports torch, so it
is cheap enough to run in continuous integration.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

TOOL_NAME = "theme_siteadapt_1229_1902_15_t08_regression_gate"
TOOL_VERSION = "1.0.0"
REPORT_SCHEMA_VERSION = "tensorlbm.siteadapt.t08.micro.v1"
REPORT_KIND = "cpu_gemm_micro"
GATE_SCHEMA_VERSION = "tensorlbm.siteadapt.t08.regression_gate.v1"

DEFAULT_MAX_RATIO = 1.25
DEFAULT_MIN_DELTA_NS = 50_000

TOP_KEYS = {
    "schema_version",
    "kind",
    "git_sha",
    "created_utc",
    "config",
    "environment",
    "kernels",
    "summary",
    "rows",
    "control_table",
}
CONFIG_KEYS = {"threads", "repeats", "warmup", "seed", "max_duration_s"}
ENV_KEYS = {"python", "torch", "machine_class"}
SUMMARY_KEYS = {
    "row_count",
    "available_count",
    "unavailable_count",
    "duration_s",
    "duration_within_budget",
    "all_numerical_gates_passed",
    "max_relative_error_fp64",
    "max_relative_error_bf16",
}
ROW_BASE_KEYS = {"precision", "shape", "route", "route_order", "order_index", "available"}
ROW_AVAILABLE_KEYS = ROW_BASE_KEYS | {
    "output_dtype",
    "relative_max_error",
    "tolerance",
    "within_tolerance",
    "median_ns",
    "min_ns",
    "max_ns",
    "samples_ns",
    "gflops",
}
ROW_UNAVAILABLE_KEYS = ROW_BASE_KEYS | {"reason"}
CONTROL_KEYS = {
    "precision",
    "shape",
    "route",
    "available",
    "latency_ratio_vs_control",
    "speedup_vs_control",
}
PRECISIONS = {"fp64", "bf16_fp32_accum"}
OUTPUT_DTYPES = {"float64", "float32", "bfloat16"}
CONTROL_ROUTE = {"fp64": "torch_mm", "bf16_fp32_accum": "torch_fp32_accum"}
KERNEL_KEYS = ("small_k", "sme_f64", "sme_bf16")

STATUS_PASS = "PASS"
STATUS_REGRESSION = "REGRESSION"
STATUS_INVALID = "INVALID"
STATUS_INCOMPARABLE = "INCOMPARABLE"
STATUS_SIDE_FAILED = "SIDE_FAILED"
NON_PASS_STATUSES = (STATUS_REGRESSION, STATUS_INVALID, STATUS_INCOMPARABLE, STATUS_SIDE_FAILED)

VERDICT_STABLE = "STABLE"
VERDICT_REGRESSED = "REGRESSED"
VERDICT_IMPROVED = "IMPROVED"
VERDICT_SKIPPED = "SKIPPED"


class ReportError(ValueError):
    """Raised when a report cannot be loaded or decoded."""


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_report(path: str | Path) -> dict[str, Any]:
    """Load one microbenchmark report, rejecting non-finite JSON constants."""

    def _reject(constant: str) -> Any:
        raise ReportError(f"non-finite JSON constant {constant!r} is not allowed")

    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - surfaced as INVALID
        raise ReportError(f"cannot read report: {exc.__class__.__name__}") from exc
    try:
        data = json.loads(text, parse_constant=_reject)
    except ReportError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ReportError(f"cannot decode report: {exc.__class__.__name__}") from exc
    if not isinstance(data, dict):
        raise ReportError("report must be a JSON object")
    return data


# --------------------------------------------------------------------------- #
# independent validation
# --------------------------------------------------------------------------- #
def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _close(got: float, expected: float, rel: float = 1e-12) -> bool:
    if not _is_finite_number(got) or not _is_finite_number(expected):
        return False
    scale = max(abs(expected), 1e-300)
    return abs(got - expected) <= rel * scale


def row_key(row: dict[str, Any]) -> tuple[str, tuple[int, ...], str]:
    return (str(row["precision"]), tuple(int(v) for v in row["shape"]), str(row["route"]))


def validate_report(report: object) -> list[str]:
    """Return every structural or self-consistency problem found in ``report``."""
    problems: list[str] = []
    if not isinstance(report, dict):
        return ["report must be a JSON object"]

    missing = sorted(TOP_KEYS - set(report))
    extra = sorted(set(report) - TOP_KEYS)
    if missing:
        problems.append(f"missing top-level keys: {missing}")
    if extra:
        problems.append(f"unknown top-level keys: {extra}")
    if problems:
        return problems

    if report["schema_version"] != REPORT_SCHEMA_VERSION:
        problems.append(f"schema_version must be {REPORT_SCHEMA_VERSION!r}")
    if report["kind"] != REPORT_KIND:
        problems.append(f"kind must be {REPORT_KIND!r}")
    git_sha = report["git_sha"]
    if git_sha is not None and not (
        isinstance(git_sha, str)
        and len(git_sha) == 40
        and all(c in "0123456789abcdef" for c in git_sha)
    ):
        problems.append("git_sha must be null or a 40-character lowercase hex string")
    if not isinstance(report["created_utc"], str) or not report["created_utc"]:
        problems.append("created_utc must be a non-empty string")

    config = report["config"]
    if not isinstance(config, dict) or set(config) != CONFIG_KEYS:
        problems.append("config keys do not match schema v1")
        return problems
    for key in ("threads", "repeats", "warmup", "seed"):
        if not _is_int(config[key]):
            problems.append(f"config.{key} must be an integer")
    if _is_int(config["threads"]) and config["threads"] < 1:
        problems.append("config.threads must be >= 1")
    if _is_int(config["repeats"]) and config["repeats"] < 3:
        problems.append("config.repeats must be >= 3")
    if _is_int(config["warmup"]) and config["warmup"] < 0:
        problems.append("config.warmup must be >= 0")
    if not _is_finite_number(config["max_duration_s"]) or config["max_duration_s"] <= 0:
        problems.append("config.max_duration_s must be finite and positive")
    if problems:
        return problems

    environment = report["environment"]
    if not isinstance(environment, dict) or set(environment) != ENV_KEYS:
        problems.append("environment keys do not match schema v1")
    elif any(not isinstance(environment[key], str) or not environment[key] for key in ENV_KEYS):
        problems.append("environment values must be non-empty strings")

    kernels = report["kernels"]
    if not isinstance(kernels, dict) or not kernels:
        problems.append("kernels must be a non-empty object")
    else:
        for name in KERNEL_KEYS:
            if name not in kernels:
                problems.append(f"kernels.{name} is missing")
        for name, status in kernels.items():
            if not isinstance(name, str) or not isinstance(status, dict) or not status:
                problems.append(f"kernels.{name} must be a non-empty object")
            elif any(not isinstance(value, bool) for value in status.values()):
                problems.append(f"kernels.{name} values must be boolean")

    rows = report["rows"]
    if not isinstance(rows, list) or not rows:
        problems.append("rows must be a non-empty array")
        return problems

    seen: set[tuple[str, tuple[int, ...], str]] = set()
    available_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        path = f"rows[{index}]"
        if not isinstance(row, dict):
            problems.append(f"{path} must be an object")
            continue
        if not ROW_BASE_KEYS.issubset(row):
            problems.append(f"{path} is missing base row keys")
            continue
        if row["precision"] not in PRECISIONS:
            problems.append(f"{path}.precision is invalid")
            continue
        shape = row["shape"]
        if (
            not isinstance(shape, list)
            or len(shape) != 3
            or any(not _is_int(size) or size < 1 for size in shape)
        ):
            problems.append(f"{path}.shape must contain three positive integers")
            continue
        if not isinstance(row["route"], str) or not row["route"]:
            problems.append(f"{path}.route must be a non-empty string")
            continue
        order = row["route_order"]
        if (
            not isinstance(order, list)
            or not order
            or any(not isinstance(name, str) or not name for name in order)
            or len(set(order)) != len(order)
            or row["route"] not in order
        ):
            problems.append(f"{path}.route_order is invalid")
            continue
        if not _is_int(row["order_index"]) or row["order_index"] < 0:
            problems.append(f"{path}.order_index must be a non-negative integer")
            continue
        if order[row["order_index"] % len(order)] != row["route"]:
            problems.append(f"{path}.order_index does not point at the row route")
        if not isinstance(row["available"], bool):
            problems.append(f"{path}.available must be boolean")
            continue
        key = row_key(row)
        if key in seen:
            problems.append(f"{path} duplicates an earlier row key")
            continue
        seen.add(key)

        if not row["available"]:
            if set(row) != ROW_UNAVAILABLE_KEYS:
                problems.append(f"{path} keys do not match the unavailable-row contract")
            elif not isinstance(row["reason"], str) or not row["reason"]:
                problems.append(f"{path}.reason must be a non-empty string")
            continue

        available_rows.append(row)
        if set(row) != ROW_AVAILABLE_KEYS:
            problems.append(f"{path} keys do not match the available-row contract")
            continue
        if row["output_dtype"] not in OUTPUT_DTYPES:
            problems.append(f"{path}.output_dtype is invalid")
        for field in ("relative_max_error", "tolerance", "gflops"):
            if not _is_finite_number(row[field]):
                problems.append(f"{path}.{field} must be finite")
        if not _is_finite_number(row["relative_max_error"]) or row["relative_max_error"] < 0:
            problems.append(f"{path}.relative_max_error must be >= 0")
        if not _is_finite_number(row["tolerance"]) or row["tolerance"] <= 0:
            problems.append(f"{path}.tolerance must be > 0")
        if not _is_finite_number(row["gflops"]) or row["gflops"] <= 0:
            problems.append(f"{path}.gflops must be > 0")
        expected_gate = (
            _is_finite_number(row["relative_max_error"])
            and _is_finite_number(row["tolerance"])
            and row["relative_max_error"] <= row["tolerance"]
        )
        if not isinstance(row["within_tolerance"], bool) or row["within_tolerance"] != expected_gate:
            problems.append(f"{path}.within_tolerance does not match the numerical gate")
        for field in ("median_ns", "min_ns", "max_ns"):
            if not _is_int(row[field]) or row[field] < 1:
                problems.append(f"{path}.{field} must be a positive integer")
        samples = row["samples_ns"]
        if (
            not isinstance(samples, list)
            or len(samples) != config["repeats"]
            or any(not _is_int(value) or value < 1 for value in samples)
        ):
            problems.append(f"{path}.samples_ns must hold config.repeats positive integers")
            continue
        if not all(_is_int(row[field]) and row[field] >= 1 for field in ("median_ns", "min_ns", "max_ns")):
            continue
        if not row["min_ns"] <= row["median_ns"] <= row["max_ns"]:
            problems.append(f"{path} timing order is inconsistent")
        if row["median_ns"] != int(round(statistics.median(samples))):
            problems.append(f"{path}.median_ns does not match samples_ns")
        if row["min_ns"] != min(samples):
            problems.append(f"{path}.min_ns does not match samples_ns")
        if row["max_ns"] != max(samples):
            problems.append(f"{path}.max_ns does not match samples_ns")
        m, k, n = (int(v) for v in shape)
        if _is_finite_number(row["gflops"]) and not _close(
            float(row["gflops"]), 2.0 * m * k * n / row["median_ns"]
        ):
            problems.append(f"{path}.gflops does not match shape and median_ns")

    group_orders: dict[tuple[str, tuple[int, ...]], tuple[str, ...]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not ROW_BASE_KEYS.issubset(row):
            continue
        if not isinstance(row["route_order"], list):
            continue
        group = (str(row["precision"]), tuple(row["shape"]))
        order = tuple(row["route_order"])
        if group_orders.setdefault(group, order) != order:
            problems.append(f"rows[{index}].route_order differs from its shape group")

    if not available_rows:
        problems.append("report has no available rows")

    controls = report["control_table"]
    if not isinstance(controls, list) or len(controls) != len(rows):
        problems.append("control_table must have one entry per row")
    else:
        groups: dict[tuple[str, tuple[int, ...]], dict[str, dict[str, Any]]] = {}
        for row in rows:
            if isinstance(row, dict) and ROW_BASE_KEYS.issubset(row):
                groups.setdefault((str(row["precision"]), tuple(row["shape"])), {})[
                    str(row["route"])
                ] = row
        for index, (control, row) in enumerate(zip(controls, rows)):
            path = f"control_table[{index}]"
            if not isinstance(control, dict) or set(control) != CONTROL_KEYS:
                problems.append(f"{path} keys do not match schema v1")
                continue
            if not isinstance(row, dict) or not ROW_BASE_KEYS.issubset(row):
                problems.append(f"{path} cannot be matched to a benchmark row")
                continue
            if any(control[field] != row[field] for field in ("precision", "shape", "route", "available")):
                problems.append(f"{path} does not match the benchmark row")
                continue
            if not row["available"]:
                if control["latency_ratio_vs_control"] is not None or control["speedup_vs_control"] is not None:
                    problems.append(f"{path} ratios must be null for unavailable rows")
                continue
            control_row = groups.get((str(row["precision"]), tuple(row["shape"])), {}).get(
                CONTROL_ROUTE[str(row["precision"])]
            )
            if control_row is None or not control_row.get("available"):
                problems.append(f"{path} has no available control route")
                continue
            if not _is_int(control_row.get("median_ns")):
                problems.append(f"{path} control median is not an integer")
                continue
            control_ns = int(control_row["median_ns"])
            median_ns = row.get("median_ns")
            if not _is_int(median_ns):
                problems.append(f"{path} row median is not an integer")
                continue
            if not _is_finite_number(control["latency_ratio_vs_control"]) or not _close(
                float(control["latency_ratio_vs_control"]), median_ns / control_ns
            ):
                problems.append(f"{path}.latency_ratio_vs_control does not match the rows")
            if not _is_finite_number(control["speedup_vs_control"]) or not _close(
                float(control["speedup_vs_control"]), control_ns / median_ns
            ):
                problems.append(f"{path}.speedup_vs_control does not match the rows")

    summary = report["summary"]
    if not isinstance(summary, dict) or set(summary) != SUMMARY_KEYS:
        problems.append("summary keys do not match schema v1")
        return problems
    if summary["row_count"] != len(rows):
        problems.append("summary.row_count mismatch")
    if summary["available_count"] != len(available_rows):
        problems.append("summary.available_count mismatch")
    if summary["unavailable_count"] != len(rows) - len(available_rows):
        problems.append("summary.unavailable_count mismatch")
    if not _is_finite_number(summary["duration_s"]) or summary["duration_s"] <= 0:
        problems.append("summary.duration_s must be finite and positive")
    else:
        expected_budget = summary["duration_s"] <= config["max_duration_s"]
        if not isinstance(summary["duration_within_budget"], bool) or (
            summary["duration_within_budget"] is not expected_budget
        ):
            problems.append("summary.duration_within_budget mismatch")
    expected_gates = all(bool(row["within_tolerance"]) for row in available_rows)
    if not isinstance(summary["all_numerical_gates_passed"], bool) or (
        summary["all_numerical_gates_passed"] is not expected_gates
    ):
        problems.append("summary.all_numerical_gates_passed mismatch")
    for precision, field in (
        ("fp64", "max_relative_error_fp64"),
        ("bf16_fp32_accum", "max_relative_error_bf16"),
    ):
        values = [
            float(row["relative_max_error"])
            for row in available_rows
            if row["precision"] == precision and _is_finite_number(row["relative_max_error"])
        ]
        if not values:
            problems.append(f"summary.{field} has no available rows to summarise")
        elif not _is_finite_number(summary[field]) or float(summary[field]) != max(values):
            problems.append(f"summary.{field} mismatch")
    return problems


def side_self_check(report: dict[str, Any]) -> str:
    """Return ``PASS`` when the report passed its own numerical and budget gates."""
    summary = report["summary"]
    if bool(summary["all_numerical_gates_passed"]) and bool(summary["duration_within_budget"]):
        return STATUS_PASS
    return STATUS_SIDE_FAILED


# --------------------------------------------------------------------------- #
# comparison
# --------------------------------------------------------------------------- #
def _side_metadata(report: dict[str, Any], label: str, source: str | None) -> dict[str, Any]:
    return {
        "label": label,
        "source": source,
        "git_sha": report.get("git_sha"),
        "created_utc": report.get("created_utc"),
        "environment": copy.deepcopy(report.get("environment")),
        "config": copy.deepcopy(report.get("config")),
        "kernels": copy.deepcopy(report.get("kernels")),
        "self_check": side_self_check(report),
    }


def comparability_reasons(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    """Return every reason the two reports may not be compared."""
    reasons: list[str] = []
    if baseline["environment"] != candidate["environment"]:
        reasons.append("environment differs")
    if baseline["kernels"] != candidate["kernels"]:
        reasons.append("kernel build flags differ")
    for key in ("threads", "repeats", "warmup", "seed"):
        if baseline["config"][key] != candidate["config"][key]:
            reasons.append(f"config.{key} differs")

    base_rows = {row_key(row): row for row in baseline["rows"]}
    cand_rows = {row_key(row): row for row in candidate["rows"]}
    only_base = sorted(set(base_rows) - set(cand_rows))
    only_cand = sorted(set(cand_rows) - set(base_rows))
    if only_base:
        reasons.append(f"routes missing from candidate: {len(only_base)}")
    if only_cand:
        reasons.append(f"routes missing from baseline: {len(only_cand)}")
    for key in sorted(set(base_rows) & set(cand_rows)):
        base_row = base_rows[key]
        cand_row = cand_rows[key]
        label = f"{key[0]}{list(key[1])}/{key[2]}"
        if base_row["available"] != cand_row["available"]:
            reasons.append(f"{label}: availability differs")
            continue
        if base_row["route_order"] != cand_row["route_order"]:
            reasons.append(f"{label}: route_order differs")
        if base_row["order_index"] != cand_row["order_index"]:
            reasons.append(f"{label}: order_index differs")
        if not base_row["available"]:
            continue
        if base_row["output_dtype"] != cand_row["output_dtype"]:
            reasons.append(f"{label}: output_dtype differs")
        if base_row["tolerance"] != cand_row["tolerance"]:
            reasons.append(f"{label}: tolerance differs")
    return reasons


def classify_row(
    base_row: dict[str, Any],
    cand_row: dict[str, Any],
    *,
    max_ratio: float,
    min_delta_ns: int,
    require_disjoint: bool,
) -> dict[str, Any]:
    """Classify one route with the predeclared conjunctive threshold."""
    base_median = int(base_row["median_ns"])
    cand_median = int(cand_row["median_ns"])
    ratio = cand_median / base_median
    delta = cand_median - base_median
    cand_slower = cand_row["min_ns"] > base_row["max_ns"]
    cand_faster = cand_row["max_ns"] < base_row["min_ns"]
    if require_disjoint:
        regressed = ratio > max_ratio and delta > min_delta_ns and cand_slower
        improved = ratio < 1.0 / max_ratio and -delta > min_delta_ns and cand_faster
    else:
        regressed = ratio > max_ratio and delta > min_delta_ns
        improved = ratio < 1.0 / max_ratio and -delta > min_delta_ns
    if regressed:
        verdict = VERDICT_REGRESSED
    elif improved:
        verdict = VERDICT_IMPROVED
    else:
        verdict = VERDICT_STABLE
    return {
        "precision": base_row["precision"],
        "shape": list(base_row["shape"]),
        "route": base_row["route"],
        "baseline_median_ns": base_median,
        "candidate_median_ns": cand_median,
        "baseline_min_ns": int(base_row["min_ns"]),
        "baseline_max_ns": int(base_row["max_ns"]),
        "candidate_min_ns": int(cand_row["min_ns"]),
        "candidate_max_ns": int(cand_row["max_ns"]),
        "median_ratio": ratio,
        "median_delta_ns": delta,
        "ranges_disjoint_candidate_slower": bool(cand_slower),
        "ranges_disjoint_candidate_faster": bool(cand_faster),
        "verdict": verdict,
    }


def _check_thresholds(max_ratio: float, min_delta_ns: int, require_disjoint: bool) -> None:
    if not _is_finite_number(max_ratio) or max_ratio <= 1.0:
        raise ValueError("max_ratio must be a finite number greater than 1")
    if not _is_int(min_delta_ns) or min_delta_ns < 0:
        raise ValueError("min_delta_ns must be a non-negative integer")
    if not isinstance(require_disjoint, bool):
        raise ValueError("require_disjoint must be boolean")


def evaluate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_ratio: float = DEFAULT_MAX_RATIO,
    min_delta_ns: int = DEFAULT_MIN_DELTA_NS,
    require_disjoint: bool = True,
    baseline_source: str | None = None,
    candidate_source: str | None = None,
) -> dict[str, Any]:
    """Compare two reports and return the full gate result."""
    _check_thresholds(max_ratio, min_delta_ns, require_disjoint)
    thresholds = {
        "max_ratio": float(max_ratio),
        "min_delta_ns": int(min_delta_ns),
        "require_disjoint": bool(require_disjoint),
    }

    base_problems = validate_report(baseline)
    cand_problems = validate_report(candidate)
    result: dict[str, Any] = {
        "gate_schema_version": GATE_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds": thresholds,
        "baseline": None,
        "candidate": None,
        "validation": {
            "baseline_problems": base_problems,
            "candidate_problems": cand_problems,
        },
        "comparability": {"comparable": False, "reasons": []},
        "rows": [],
        "notes": [],
        "summary": {},
    }

    if base_problems or cand_problems:
        result["summary"] = {
            "status": STATUS_INVALID,
            "row_count": 0,
            "compared_count": 0,
            "skipped_count": 0,
            "regressed_count": 0,
            "improved_count": 0,
            "stable_count": 0,
            "max_ratio": None,
            "min_ratio": None,
            "median_ratio": None,
        }
        return result

    result["baseline"] = _side_metadata(baseline, "baseline", baseline_source)
    result["candidate"] = _side_metadata(candidate, "candidate", candidate_source)

    if result["baseline"]["self_check"] != STATUS_PASS or result["candidate"]["self_check"] != STATUS_PASS:
        result["summary"] = {
            "status": STATUS_SIDE_FAILED,
            "row_count": len(baseline["rows"]),
            "compared_count": 0,
            "skipped_count": 0,
            "regressed_count": 0,
            "improved_count": 0,
            "stable_count": 0,
            "max_ratio": None,
            "min_ratio": None,
            "median_ratio": None,
        }
        return result

    reasons = comparability_reasons(baseline, candidate)
    result["comparability"] = {"comparable": not reasons, "reasons": reasons}
    if reasons:
        result["summary"] = {
            "status": STATUS_INCOMPARABLE,
            "row_count": len(baseline["rows"]),
            "compared_count": 0,
            "skipped_count": 0,
            "regressed_count": 0,
            "improved_count": 0,
            "stable_count": 0,
            "max_ratio": None,
            "min_ratio": None,
            "median_ratio": None,
        }
        return result

    base_rows = {row_key(row): row for row in baseline["rows"]}
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    if baseline["config"]["max_duration_s"] != candidate["config"]["max_duration_s"]:
        notes.append("config.max_duration_s differs; it is a budget, not a workload parameter")
    if baseline["git_sha"] != candidate["git_sha"]:
        notes.append("reports come from different commits")
    for key in sorted(base_rows):
        base_row = base_rows[key]
        cand_row = next(row for row in candidate["rows"] if row_key(row) == key)
        if not base_row["available"]:
            rows.append(
                {
                    "precision": base_row["precision"],
                    "shape": list(base_row["shape"]),
                    "route": base_row["route"],
                    "verdict": VERDICT_SKIPPED,
                    "reason": base_row["reason"],
                }
            )
            continue
        if base_row["relative_max_error"] != cand_row["relative_max_error"]:
            notes.append(
                f"{key[0]}{list(key[1])}/{key[2]}: relative_max_error differs between runs"
            )
        rows.append(
            classify_row(
                base_row,
                cand_row,
                max_ratio=max_ratio,
                min_delta_ns=min_delta_ns,
                require_disjoint=require_disjoint,
            )
        )

    compared = [row for row in rows if row["verdict"] != VERDICT_SKIPPED]
    ratios = [float(row["median_ratio"]) for row in compared]
    regressed = sum(1 for row in compared if row["verdict"] == VERDICT_REGRESSED)
    improved = sum(1 for row in compared if row["verdict"] == VERDICT_IMPROVED)
    if not compared:
        status = STATUS_INCOMPARABLE
        result["comparability"] = {
            "comparable": False,
            "reasons": ["no available rows to compare"],
        }
    elif regressed:
        status = STATUS_REGRESSION
    else:
        status = STATUS_PASS
    result["rows"] = rows
    result["notes"] = notes
    result["summary"] = {
        "status": status,
        "row_count": len(rows),
        "compared_count": len(compared),
        "skipped_count": len(rows) - len(compared),
        "regressed_count": regressed,
        "improved_count": improved,
        "stable_count": len(compared) - regressed - improved,
        "max_ratio": max(ratios) if ratios else None,
        "min_ratio": min(ratios) if ratios else None,
        "median_ratio": float(statistics.median(ratios)) if ratios else None,
    }
    return result


def exit_code_for(status: str) -> int:
    if status == STATUS_PASS:
        return 0
    if status == STATUS_REGRESSION:
        return 1
    return 2


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    thresholds = result["thresholds"]
    lines = [
        "# CPU GEMM microbenchmark cross-run regression gate",
        "",
        f"- status: `{summary['status']}`",
        f"- compared routes: {summary['compared_count']} (skipped {summary['skipped_count']})",
        f"- regressed: {summary['regressed_count']}, improved: {summary['improved_count']},"
        f" stable: {summary['stable_count']}",
        f"- thresholds: max_ratio={thresholds['max_ratio']},"
        f" min_delta_ns={thresholds['min_delta_ns']},"
        f" require_disjoint={thresholds['require_disjoint']}",
    ]
    if summary["max_ratio"] is not None:
        lines.append(
            f"- median ratio range: {summary['min_ratio']:.4f} .. {summary['max_ratio']:.4f}"
            f" (median {summary['median_ratio']:.4f})"
        )
    problems = result["validation"]
    for label in ("baseline", "candidate"):
        for problem in problems[f"{label}_problems"]:
            lines.append(f"- {label} invalid: {problem}")
    for reason in result["comparability"]["reasons"]:
        lines.append(f"- not comparable: {reason}")
    for note in result["notes"]:
        lines.append(f"- note: {note}")
    lines.extend(
        [
            "",
            "| precision | shape | route | base median (ns) | cand median (ns) | ratio |"
            " delta (ns) | base range (ns) | cand range (ns) | verdict |",
            "|---|---|---|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for row in result["rows"]:
        if row["verdict"] == VERDICT_SKIPPED:
            lines.append(
                f"| {row['precision']} | {row['shape']} | {row['route']} | - | - | - | - | - | - |"
                f" SKIPPED |"
            )
            continue
        lines.append(
            f"| {row['precision']} | {row['shape']} | {row['route']} |"
            f" {row['baseline_median_ns']} | {row['candidate_median_ns']} |"
            f" {row['median_ratio']:.4f} | {row['median_delta_ns']} |"
            f" {row['baseline_min_ns']}-{row['baseline_max_ns']} |"
            f" {row['candidate_min_ns']}-{row['candidate_max_ns']} | {row['verdict']} |"
        )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# predeclared mutation battery
# --------------------------------------------------------------------------- #
def _first_available_row(report: dict[str, Any]) -> dict[str, Any]:
    return next(row for row in report["rows"] if row["available"])


def _first_available_non_control_row(report: dict[str, Any]) -> dict[str, Any]:
    """Return an available row that is not the control route of its group."""
    for row in report["rows"]:
        if row["available"] and row["route"] != CONTROL_ROUTE[str(row["precision"])]:
            return row
    raise ValueError("report has no non-control available row")


def _group_key(row: dict[str, Any]) -> tuple[str, tuple[int, ...]]:
    return (str(row["precision"]), tuple(int(v) for v in row["shape"]))


def _scale_row_timing(row: dict[str, Any], factor: float) -> None:
    """Scale one available row's timing consistently (samples, median, range, GFLOPs)."""
    row["samples_ns"] = [max(1, int(round(value * factor))) for value in row["samples_ns"]]
    row["median_ns"] = int(round(statistics.median(row["samples_ns"])))
    row["min_ns"] = min(row["samples_ns"])
    row["max_ns"] = max(row["samples_ns"])
    m, k, n = (int(v) for v in row["shape"])
    row["gflops"] = 2.0 * m * k * n / row["median_ns"]


def _rescale_control_table(report: dict[str, Any]) -> None:
    """Recompute the control ratios after the row medians changed."""
    groups: dict[tuple[str, tuple[int, ...]], dict[str, dict[str, Any]]] = {}
    for row in report["rows"]:
        groups.setdefault((str(row["precision"]), tuple(row["shape"])), {})[str(row["route"])] = row
    for control in report["control_table"]:
        if not control["available"]:
            continue
        group = groups[(str(control["precision"]), tuple(control["shape"]))]
        control_row = group[CONTROL_ROUTE[str(control["precision"])]]
        row = group[str(control["route"])]
        control["latency_ratio_vs_control"] = row["median_ns"] / control_row["median_ns"]
        control["speedup_vs_control"] = control_row["median_ns"] / row["median_ns"]


def _mut_median_only(report: dict[str, Any]) -> None:
    _first_available_row(report)["median_ns"] *= 3


def _mut_samples_only(report: dict[str, Any]) -> None:
    row = _first_available_row(report)
    row["samples_ns"] = [value * 3 for value in row["samples_ns"]]


def _mut_min_max(report: dict[str, Any]) -> None:
    row = _first_available_row(report)
    row["min_ns"] = max(1, row["min_ns"] // 2)
    row["max_ns"] = row["max_ns"] * 2


def _mut_gflops(report: dict[str, Any]) -> None:
    _first_available_row(report)["gflops"] *= 1.5


def _mut_control_ratio(report: dict[str, Any]) -> None:
    for control in report["control_table"]:
        if control["available"]:
            control["latency_ratio_vs_control"] *= 1.01
            return


def _mut_availability(report: dict[str, Any]) -> None:
    row = _first_available_non_control_row(report)
    row["available"] = False
    row["reason"] = "route unavailable"
    for field in (
        "output_dtype",
        "relative_max_error",
        "tolerance",
        "within_tolerance",
        "median_ns",
        "min_ns",
        "max_ns",
        "samples_ns",
        "gflops",
    ):
        row.pop(field)
    for control in report["control_table"]:
        if control["route"] == row["route"] and control["shape"] == row["shape"]:
            control["available"] = False
            control["latency_ratio_vs_control"] = None
            control["speedup_vs_control"] = None
    available = [r for r in report["rows"] if r["available"]]
    report["summary"]["available_count"] = len(available)
    report["summary"]["unavailable_count"] = len(report["rows"]) - len(available)
    report["summary"]["all_numerical_gates_passed"] = all(r["within_tolerance"] for r in available)
    for precision, field in (
        ("fp64", "max_relative_error_fp64"),
        ("bf16_fp32_accum", "max_relative_error_bf16"),
    ):
        values = [float(r["relative_max_error"]) for r in available if r["precision"] == precision]
        report["summary"][field] = max(values)


def _mut_drop_row(report: dict[str, Any]) -> None:
    row = _first_available_non_control_row(report)
    key = (row["precision"], row["shape"], row["route"])
    report["rows"] = [r for r in report["rows"] if (r["precision"], r["shape"], r["route"]) != key]
    report["control_table"] = [
        c
        for c in report["control_table"]
        if (c["precision"], c["shape"], c["route"]) != key
    ]
    available = [r for r in report["rows"] if r["available"]]
    report["summary"]["row_count"] = len(report["rows"])
    report["summary"]["available_count"] = len(available)
    report["summary"]["unavailable_count"] = len(report["rows"]) - len(available)
    report["summary"]["all_numerical_gates_passed"] = all(r["within_tolerance"] for r in available)
    for precision, field in (
        ("fp64", "max_relative_error_fp64"),
        ("bf16_fp32_accum", "max_relative_error_bf16"),
    ):
        values = [float(r["relative_max_error"]) for r in available if r["precision"] == precision]
        report["summary"][field] = max(values)


def _mut_duplicate_row(report: dict[str, Any]) -> None:
    row = copy.deepcopy(_first_available_row(report))
    report["rows"].append(row)
    report["control_table"].append(copy.deepcopy(report["control_table"][0]))
    report["summary"]["row_count"] = len(report["rows"])


def _mut_rename_route(report: dict[str, Any]) -> None:
    target = _first_available_non_control_row(report)
    group = _group_key(target)
    old = str(target["route"])
    new = old + "_v2"
    for row in report["rows"]:
        if _group_key(row) != group:
            continue
        row["route_order"] = [new if name == old else name for name in row["route_order"]]
        if row["route"] == old:
            row["route"] = new
        row["order_index"] = row["route_order"].index(row["route"])
    for control in report["control_table"]:
        if _group_key(control) == group and control["route"] == old:
            control["route"] = new


def _mut_shape(report: dict[str, Any]) -> None:
    group = _group_key(_first_available_row(report))
    for row in report["rows"]:
        if _group_key(row) == group:
            row["shape"] = [row["shape"][0], row["shape"][1], row["shape"][2] + 1]
            if row["available"]:
                m, k, n = (int(v) for v in row["shape"])
                row["gflops"] = 2.0 * m * k * n / row["median_ns"]
    for control in report["control_table"]:
        if _group_key(control) == group:
            control["shape"] = [control["shape"][0], control["shape"][1], control["shape"][2] + 1]


def _mut_machine_class(report: dict[str, Any]) -> None:
    report["environment"]["machine_class"] = "x86-64"


def _mut_torch(report: dict[str, Any]) -> None:
    report["environment"]["torch"] = report["environment"]["torch"] + "+cu000"


def _mut_threads(report: dict[str, Any]) -> None:
    report["config"]["threads"] = report["config"]["threads"] + 1


def _mut_seed(report: dict[str, Any]) -> None:
    report["config"]["seed"] = report["config"]["seed"] + 1


def _mut_repeats(report: dict[str, Any]) -> None:
    report["config"]["repeats"] = report["config"]["repeats"] + 1


def _mut_schema(report: dict[str, Any]) -> None:
    report["schema_version"] = REPORT_SCHEMA_VERSION + ".x"


def _mut_tolerance(report: dict[str, Any]) -> None:
    row = _first_available_row(report)
    row["tolerance"] = row["tolerance"] * 10.0


def _mut_dtype(report: dict[str, Any]) -> None:
    _first_available_row(report)["output_dtype"] = "float32"


def _mut_kernel_flag(report: dict[str, Any]) -> None:
    report["kernels"]["small_k"]["available"] = not report["kernels"]["small_k"]["available"]


def _mut_route_order(report: dict[str, Any]) -> None:
    group = _group_key(_first_available_row(report))
    for row in report["rows"]:
        if _group_key(row) == group:
            row["route_order"] = list(reversed(row["route_order"]))
            row["order_index"] = row["route_order"].index(row["route"])


def _mut_numerical_gate(report: dict[str, Any]) -> None:
    row = _first_available_row(report)
    row["relative_max_error"] = row["tolerance"] * 10.0
    row["within_tolerance"] = False
    available = [r for r in report["rows"] if r["available"]]
    report["summary"]["all_numerical_gates_passed"] = all(r["within_tolerance"] for r in available)
    precision = row["precision"]
    field = "max_relative_error_fp64" if precision == "fp64" else "max_relative_error_bf16"
    report["summary"][field] = max(
        float(r["relative_max_error"]) for r in available if r["precision"] == precision
    )


def _mut_duration_budget(report: dict[str, Any]) -> None:
    report["summary"]["duration_s"] = report["config"]["max_duration_s"] * 2.0
    report["summary"]["duration_within_budget"] = False


def _mut_unknown_key(report: dict[str, Any]) -> None:
    report["extra_field"] = 1


def _mut_gate_lie(report: dict[str, Any]) -> None:
    row = _first_available_row(report)
    row["relative_max_error"] = row["tolerance"] * 10.0
    row["within_tolerance"] = True


def _mut_summary_key(report: dict[str, Any]) -> None:
    report["summary"].pop("row_count")


def _mut_drop_sample(report: dict[str, Any]) -> None:
    _first_available_row(report)["samples_ns"].pop()


def _mut_order_violation(report: dict[str, Any]) -> None:
    row = _first_available_row(report)
    row["min_ns"] = row["max_ns"] + 1


def _mut_uniform_slowdown(report: dict[str, Any]) -> None:
    for row in report["rows"]:
        if row["available"]:
            _scale_row_timing(row, 3.0)
    _rescale_control_table(report)


Mutations = tuple[str, str, str, str, Callable[[dict[str, Any]], None]]
MUTATIONS: tuple[Mutations, ...] = (
    ("median_only", "multiply one median_ns by 3 without touching samples", "candidate", STATUS_INVALID, _mut_median_only),
    ("samples_only", "multiply one samples_ns by 3 without touching the summary", "candidate", STATUS_INVALID, _mut_samples_only),
    ("min_max", "shrink min_ns and inflate max_ns of one row", "candidate", STATUS_INVALID, _mut_min_max),
    ("gflops", "multiply one gflops by 1.5", "candidate", STATUS_INVALID, _mut_gflops),
    ("control_ratio", "multiply one control ratio by 1.01", "candidate", STATUS_INVALID, _mut_control_ratio),
    ("order_violation", "set min_ns above max_ns", "candidate", STATUS_INVALID, _mut_order_violation),
    ("drop_sample", "remove one timing sample", "candidate", STATUS_INVALID, _mut_drop_sample),
    ("repeats_drift", "increment config.repeats without resampling", "candidate", STATUS_INVALID, _mut_repeats),
    ("schema_drift", "append a suffix to schema_version", "candidate", STATUS_INVALID, _mut_schema),
    ("unknown_key", "add an unknown top-level key", "candidate", STATUS_INVALID, _mut_unknown_key),
    ("gate_lie", "claim within_tolerance for an out-of-tolerance error", "candidate", STATUS_INVALID, _mut_gate_lie),
    ("summary_key", "drop summary.row_count", "candidate", STATUS_INVALID, _mut_summary_key),
    ("duplicate_row", "append a duplicate of one row", "candidate", STATUS_INVALID, _mut_duplicate_row),
    ("availability_flip", "mark one non-control available route unavailable consistently", "candidate", STATUS_INCOMPARABLE, _mut_availability),
    ("drop_row", "remove one non-control row and its control entry", "candidate", STATUS_INCOMPARABLE, _mut_drop_row),
    ("rename_route", "rename one non-control route across its shape group", "candidate", STATUS_INCOMPARABLE, _mut_rename_route),
    ("shape_drift", "grow one shape by one cell across its shape group", "candidate", STATUS_INCOMPARABLE, _mut_shape),
    ("machine_class_drift", "change environment.machine_class", "candidate", STATUS_INCOMPARABLE, _mut_machine_class),
    ("torch_drift", "change environment.torch", "candidate", STATUS_INCOMPARABLE, _mut_torch),
    ("threads_drift", "increment config.threads", "candidate", STATUS_INCOMPARABLE, _mut_threads),
    ("seed_drift", "increment config.seed", "candidate", STATUS_INCOMPARABLE, _mut_seed),
    ("tolerance_drift", "multiply one tolerance by 10", "candidate", STATUS_INCOMPARABLE, _mut_tolerance),
    ("dtype_drift", "change one output_dtype", "candidate", STATUS_INCOMPARABLE, _mut_dtype),
    ("kernel_flag_drift", "flip one kernel build flag", "candidate", STATUS_INCOMPARABLE, _mut_kernel_flag),
    ("route_order_drift", "reverse one route_order across its shape group", "candidate", STATUS_INCOMPARABLE, _mut_route_order),
    ("numerical_gate_failed", "push one error above tolerance and refresh the summary", "candidate", STATUS_SIDE_FAILED, _mut_numerical_gate),
    ("duration_over_budget", "double the duration beyond the budget", "candidate", STATUS_SIDE_FAILED, _mut_duration_budget),
    ("baseline_median_only", "multiply one baseline median_ns by 3", "baseline", STATUS_INVALID, _mut_median_only),
    ("baseline_machine_class_drift", "change the baseline machine class", "baseline", STATUS_INCOMPARABLE, _mut_machine_class),
    ("uniform_slowdown", "scale every available candidate timing by 3 consistently", "candidate", STATUS_REGRESSION, _mut_uniform_slowdown),
)


def run_mutations(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_ratio: float = DEFAULT_MAX_RATIO,
    min_delta_ns: int = DEFAULT_MIN_DELTA_NS,
    require_disjoint: bool = True,
) -> dict[str, Any]:
    """Apply every predeclared mutation and record how the gate responded."""
    probes: list[dict[str, Any]] = []
    for name, description, side, expected, mutate in MUTATIONS:
        base = copy.deepcopy(baseline)
        cand = copy.deepcopy(candidate)
        error: str | None = None
        try:
            mutate(base if side == "baseline" else cand)
            result = evaluate(
                base,
                cand,
                max_ratio=max_ratio,
                min_delta_ns=min_delta_ns,
                require_disjoint=require_disjoint,
            )
            status = str(result["summary"]["status"])
        except Exception as exc:  # noqa: BLE001 - a crash is a finding, not a pass
            status = "CRASH"
            error = f"{exc.__class__.__name__}: {exc}"
        probes.append(
            {
                "name": name,
                "description": description,
                "side": side,
                "expected_status": expected,
                "status": status,
                "caught": status != STATUS_PASS,
                "matches_expected": status == expected,
                "error": error,
            }
        )
    uncaught = [probe["name"] for probe in probes if not probe["caught"]]
    mismatched = [probe["name"] for probe in probes if not probe["matches_expected"]]
    crashes = [probe["name"] for probe in probes if probe["status"] == "CRASH"]
    return {
        "probe_count": len(probes),
        "caught_count": sum(1 for probe in probes if probe["caught"]),
        "uncaught": uncaught,
        "status_mismatch": mismatched,
        "crashes": crashes,
        "all_caught": not uncaught,
        "all_expected": not mismatched and not crashes,
        "probes": probes,
    }


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #
def _source_name(path: str | Path) -> str:
    return Path(path).name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", required=True, help="baseline microbenchmark result JSON")
    parser.add_argument("--candidate", required=True, help="candidate microbenchmark result JSON")
    parser.add_argument("--out-json", default=None, help="write the gate result JSON here")
    parser.add_argument("--out-md", default=None, help="write the comparison table here")
    parser.add_argument("--max-ratio", type=float, default=DEFAULT_MAX_RATIO)
    parser.add_argument("--min-delta-ns", type=int, default=DEFAULT_MIN_DELTA_NS)
    parser.add_argument(
        "--no-require-disjoint",
        action="store_true",
        help="drop the non-overlapping-range condition (not the default)",
    )
    parser.add_argument(
        "--mutations",
        action="store_true",
        help="also run the predeclared mutation battery on the pair",
    )
    args = parser.parse_args(argv)
    try:
        _check_thresholds(args.max_ratio, args.min_delta_ns, not args.no_require_disjoint)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        baseline = load_report(args.baseline)
        candidate = load_report(args.candidate)
    except ReportError as exc:
        payload = {
            "gate_schema_version": GATE_SCHEMA_VERSION,
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "thresholds": {
                "max_ratio": args.max_ratio,
                "min_delta_ns": args.min_delta_ns,
                "require_disjoint": not args.no_require_disjoint,
            },
            "validation": {"load_error": str(exc)},
            "summary": {"status": STATUS_INVALID},
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        print(json.dumps({"status": STATUS_INVALID, "error": str(exc)}, allow_nan=False))
        return exit_code_for(STATUS_INVALID)

    result = evaluate(
        baseline,
        candidate,
        max_ratio=args.max_ratio,
        min_delta_ns=args.min_delta_ns,
        require_disjoint=not args.no_require_disjoint,
        baseline_source=_source_name(args.baseline),
        candidate_source=_source_name(args.candidate),
    )
    if args.mutations:
        result["mutations"] = run_mutations(
            baseline,
            candidate,
            max_ratio=args.max_ratio,
            min_delta_ns=args.min_delta_ns,
            require_disjoint=not args.no_require_disjoint,
        )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(render_markdown(result), encoding="utf-8")

    summary = result["summary"]
    print(
        json.dumps(
            {
                "status": summary["status"],
                "compared": summary["compared_count"],
                "regressed": summary["regressed_count"],
                "improved": summary["improved_count"],
                "max_ratio": summary["max_ratio"],
                "min_ratio": summary["min_ratio"],
            },
            allow_nan=False,
        )
    )
    return exit_code_for(str(summary["status"]))


if __name__ == "__main__":
    raise SystemExit(main())
