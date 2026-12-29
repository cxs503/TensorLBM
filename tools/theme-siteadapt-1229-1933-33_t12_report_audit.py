#!/usr/bin/env python3
"""Fail-closed contract audit for the T12 thread-scaling report.

The auditor independently recomputes every timing summary from ``samples_ms``
and every recommendation from the per-thread rows.  It also checks workload
completeness, thread-set equality, canonical row order, exact key sets, finite
positive timings, and report identity fields.  A predeclared mutation catalogue
turns the contract into an executable negative test suite.

Only the Python standard library is required unless ``--legacy-source`` is used;
that optional probe imports the legacy benchmark solely to record which
mutations its validator falsely accepts.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import types
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

SCHEMA_VERSION = "tensorlbm.siteadapt.t12.thread_scale.v1"
AUDIT_SCHEMA_VERSION = "tensorlbm.siteadapt.t12.report_audit.v1"
REL_TOL = 1e-12
MIN_REPEATS = 3
EXPECTED_GEMM_SHAPES = ((19, 19, 4096), (19, 19, 65536))
EXPECTED_GRIDS = (8, 32)

TOP_KEYS = {
    "schema",
    "machine_class",
    "git_sha",
    "generated_at",
    "threads",
    "repeats",
    "warmup",
    "seed",
    "gemm",
    "step",
    "duration_s",
}
GEMM_WORKLOAD_KEYS = {"shape", "rows", "recommended"}
STEP_WORKLOAD_KEYS = {"grid", "cells", "rows", "recommended"}
GEMM_ROW_KEYS = {"shape", "threads", "median_ms", "min_ms", "max_ms", "samples_ms"}
STEP_ROW_KEYS = {
    "grid",
    "cells",
    "threads",
    "median_ms",
    "min_ms",
    "max_ms",
    "samples_ms",
}
RECOMMENDED_KEYS = {
    "recommended_threads",
    "best_median_ms",
    "full_core_threads",
    "full_core_median_ms",
    "full_core_penalty_ratio",
}


class ContractError(ValueError):
    """A report violates the strict T12 contract."""


def _fail(path: str, message: str) -> None:
    raise ContractError(f"{path}: {message}")


def _exact_keys(value: object, expected: set[str], path: str) -> dict[str, object]:
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details = []
        if missing:
            details.append(f"missing keys {missing}")
        if extra:
            details.append(f"unexpected keys {extra}")
        _fail(path, "; ".join(details))
    return value


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive_int(value: object, path: str) -> int:
    if not _is_int(value) or value < 1:
        _fail(path, "must be a positive integer")
    return int(value)


def _nonnegative_int(value: object, path: str) -> int:
    if not _is_int(value) or value < 0:
        _fail(path, "must be a non-negative integer")
    return int(value)


def _positive_finite(value: object, path: str) -> float:
    if not _is_finite_number(value) or value <= 0:
        _fail(path, "must be a finite positive number")
    return float(value)


def _close(actual: object, expected: float, path: str, errors: list[float]) -> float:
    value = _positive_finite(actual, path)
    if not math.isclose(value, expected, rel_tol=REL_TOL, abs_tol=0.0):
        _fail(path, f"expected {expected!r}, got {value!r}")
    error = abs(value - expected) / abs(expected)
    errors.append(error)
    return error


def _validate_identity(report: dict[str, object]) -> None:
    if report["schema"] != SCHEMA_VERSION:
        _fail("schema", f"must be {SCHEMA_VERSION!r}")
    if report["machine_class"] not in {"arm64", "x86-64", "other"}:
        _fail("machine_class", "must be one of arm64, x86-64, other")
    git_sha = report["git_sha"]
    if git_sha is not None and (
        not isinstance(git_sha, str)
        or len(git_sha) != 40
        or any(char not in "0123456789abcdef" for char in git_sha)
    ):
        _fail("git_sha", "must be null or 40 lowercase hexadecimal characters")
    generated_at = report["generated_at"]
    if not isinstance(generated_at, str) or not generated_at:
        _fail("generated_at", "must be a non-empty ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(generated_at)
    except ValueError as exc:
        raise ContractError("generated_at: invalid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        _fail("generated_at", "must include a timezone")
    _positive_finite(report["duration_s"], "duration_s")


def _validate_threads(report: dict[str, object]) -> list[int]:
    threads = report["threads"]
    if not isinstance(threads, list) or not threads:
        _fail("threads", "must be a non-empty array")
    checked = [_positive_int(value, f"threads[{index}]") for index, value in enumerate(threads)]
    if len(set(checked)) != len(checked):
        _fail("threads", "must not contain duplicates")
    return checked


def _validate_samples(row: dict[str, object], repeats: int, path: str) -> list[float]:
    samples = row["samples_ms"]
    if not isinstance(samples, list):
        _fail(f"{path}.samples_ms", "must be an array")
    if len(samples) != repeats:
        _fail(f"{path}.samples_ms", f"must contain exactly repeats={repeats} values")
    return [_positive_finite(value, f"{path}.samples_ms[{index}]") for index, value in enumerate(samples)]


def _validate_row(
    row: object,
    *,
    path: str,
    row_keys: set[str],
    identity: dict[str, object],
    threads: list[int],
    repeats: int,
    errors: list[float],
) -> dict[str, object]:
    row = _exact_keys(row, row_keys, path)
    for key, expected in identity.items():
        if row[key] != expected:
            _fail(f"{path}.{key}", f"expected {expected!r}, got {row[key]!r}")
    thread_value = _positive_int(row["threads"], f"{path}.threads")
    if thread_value not in threads:
        _fail(f"{path}.threads", "must be one of report.threads")
    samples = _validate_samples(row, repeats, path)
    expected_min = min(samples)
    expected_max = max(samples)
    expected_median = float(statistics.median(samples))
    min_value = _positive_finite(row["min_ms"], f"{path}.min_ms")
    median_value = _positive_finite(row["median_ms"], f"{path}.median_ms")
    max_value = _positive_finite(row["max_ms"], f"{path}.max_ms")
    if min_value != expected_min:
        _fail(f"{path}.min_ms", f"expected {expected_min!r}, got {min_value!r}")
    _close(median_value, expected_median, f"{path}.median_ms", errors)
    if max_value != expected_max:
        _fail(f"{path}.max_ms", f"expected {expected_max!r}, got {max_value!r}")
    if not (min_value <= median_value <= max_value):
        _fail(path, "min_ms <= median_ms <= max_ms is required")
    return row


def _validate_recommendation(
    value: object,
    rows: list[dict[str, object]],
    path: str,
    errors: list[float],
) -> None:
    rec = _exact_keys(value, RECOMMENDED_KEYS, path)
    best = min(rows, key=lambda row: (float(row["median_ms"]), int(row["threads"])))
    full = max(rows, key=lambda row: int(row["threads"]))
    best_median = float(best["median_ms"])
    full_median = float(full["median_ms"])
    expected_ratio = full_median / best_median
    recommended_threads = _positive_int(rec["recommended_threads"], f"{path}.recommended_threads")
    full_core_threads = _positive_int(rec["full_core_threads"], f"{path}.full_core_threads")
    if recommended_threads != int(best["threads"]):
        _fail(f"{path}.recommended_threads", f"expected {best['threads']!r}")
    _close(rec["best_median_ms"], best_median, f"{path}.best_median_ms", errors)
    if full_core_threads != int(full["threads"]):
        _fail(f"{path}.full_core_threads", f"expected {full['threads']!r}")
    _close(rec["full_core_median_ms"], full_median, f"{path}.full_core_median_ms", errors)
    ratio = _positive_finite(rec["full_core_penalty_ratio"], f"{path}.full_core_penalty_ratio")
    if ratio < 1.0:
        _fail(f"{path}.full_core_penalty_ratio", "must be >= 1")
    _close(ratio, expected_ratio, f"{path}.full_core_penalty_ratio", errors)


def _validate_workloads(
    report: dict[str, object],
    threads: list[int],
    repeats: int,
    warmup: int,
    errors: list[float],
) -> tuple[int, int, float]:
    row_count = 0
    sample_count = 0
    minimum_work_ms = 0.0
    for section, expected_identities, workload_keys, row_keys in (
        (
            "gemm",
            [{"shape": list(shape)} for shape in EXPECTED_GEMM_SHAPES],
            GEMM_WORKLOAD_KEYS,
            GEMM_ROW_KEYS,
        ),
        (
            "step",
            [{"grid": grid, "cells": grid**3} for grid in EXPECTED_GRIDS],
            STEP_WORKLOAD_KEYS,
            STEP_ROW_KEYS,
        ),
    ):
        workloads = report[section]
        if not isinstance(workloads, list):
            _fail(section, "must be an array")
        if len(workloads) != len(expected_identities):
            _fail(section, f"must contain exactly {len(expected_identities)} workloads")
        for index, (workload, identity) in enumerate(zip(workloads, expected_identities, strict=True)):
            path = f"{section}[{index}]"
            workload = _exact_keys(workload, workload_keys, path)
            for key, expected in identity.items():
                if workload[key] != expected:
                    _fail(f"{path}.{key}", f"expected {expected!r}, got {workload[key]!r}")
            rows = workload["rows"]
            if not isinstance(rows, list):
                _fail(f"{path}.rows", "must be an array")
            if len(rows) != len(threads):
                _fail(f"{path}.rows", f"must contain exactly {len(threads)} rows")
            checked_rows: list[dict[str, object]] = []
            for row_index, row in enumerate(rows):
                checked_rows.append(
                    _validate_row(
                        row,
                        path=f"{path}.rows[{row_index}]",
                        row_keys=row_keys,
                        identity=identity,
                        threads=threads,
                        repeats=repeats,
                        errors=errors,
                    )
                )
            row_threads = [int(row["threads"]) for row in checked_rows]
            if row_threads != sorted(threads):
                _fail(f"{path}.rows", "threads must be unique, complete, and sorted ascending")
            _validate_recommendation(workload["recommended"], checked_rows, f"{path}.recommended", errors)
            row_count += len(checked_rows)
            sample_count += sum(len(row["samples_ms"]) for row in checked_rows)
            minimum_work_ms += sum(
                (warmup + repeats) * float(row["min_ms"]) for row in checked_rows
            )
    return row_count, sample_count, minimum_work_ms


def validate_report(report: object) -> dict[str, object]:
    """Validate a report and return independently recomputed metrics."""
    report = _exact_keys(report, TOP_KEYS, "report")
    _validate_identity(report)
    threads = _validate_threads(report)
    repeats = _positive_int(report["repeats"], "repeats")
    if repeats < MIN_REPEATS:
        _fail("repeats", f"must be >= {MIN_REPEATS} for a performance evidence report")
    warmup = _nonnegative_int(report["warmup"], "warmup")
    if not _is_int(report["seed"]):
        _fail("seed", "must be an integer")
    errors: list[float] = []
    row_count, sample_count, minimum_work_ms = _validate_workloads(
        report, threads, repeats, warmup, errors
    )
    duration_s = float(report["duration_s"])
    minimum_duration_s = minimum_work_ms / 1e3
    if duration_s < minimum_duration_s:
        _fail(
            "duration_s",
            f"must be >= sequential minimum work {minimum_duration_s!r} seconds",
        )
    recomputed_value_count = row_count * 3 + (len(EXPECTED_GEMM_SHAPES) + len(EXPECTED_GRIDS)) * 5
    return {
        "workload_count": len(EXPECTED_GEMM_SHAPES) + len(EXPECTED_GRIDS),
        "row_count": row_count,
        "sample_count": sample_count,
        "recomputed_value_count": recomputed_value_count,
        "max_recompute_relative_error": max(errors, default=0.0),
        "minimum_duration_s": minimum_duration_s,
    }


def _reject_constant(value: str) -> None:
    raise ContractError(f"non-finite JSON constant {value!r} is not allowed")


def _unique_object(pairs: Iterable[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_report(path: Path) -> object:
    """Load strict JSON, rejecting duplicate keys and NaN/Infinity constants."""
    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_object)


def _canonical_sha256(report: object) -> str:
    try:
        text = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except ValueError:
        # Invalid in-memory reports may contain NaN/Infinity.  Hash their
        # deterministic Python JSON representation so the audit can report
        # the contract violation instead of crashing before validation.
        text = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _first_row(report: dict[str, object]) -> dict[str, object]:
    return report["gemm"][0]["rows"][0]


def _set(path: tuple[object, ...], value: object) -> Callable[[dict[str, object]], None]:
    def mutate(report: dict[str, object]) -> None:
        target: object = report
        for key in path[:-1]:
            target = target[key]  # type: ignore[index]
        target[path[-1]] = value  # type: ignore[index]

    return mutate


def _mutate_samples_value(report: dict[str, object]) -> None:
    row = _first_row(report)
    row["samples_ms"][0] = float(row["samples_ms"][0]) * 1.25


def _mutate_samples_empty(report: dict[str, object]) -> None:
    _first_row(report)["samples_ms"] = []


def _mutate_samples_extra(report: dict[str, object]) -> None:
    row = _first_row(report)
    row["samples_ms"].append(float(row["samples_ms"][-1]))


def _mutate_samples_negative(report: dict[str, object]) -> None:
    _first_row(report)["samples_ms"][0] = -1.0


def _mutate_samples_nan(report: dict[str, object]) -> None:
    _first_row(report)["samples_ms"][0] = float("nan")


def _mutate_samples_inf(report: dict[str, object]) -> None:
    _first_row(report)["samples_ms"][0] = float("inf")


def _mutate_median_summary(report: dict[str, object]) -> None:
    row = _first_row(report)
    low = float(row["min_ms"])
    high = float(row["max_ms"])
    current = float(row["median_ms"])
    row["median_ms"] = low + 0.25 * (high - low) if high > low else current * 1.01


def _mutate_min_summary(report: dict[str, object]) -> None:
    row = _first_row(report)
    row["min_ms"] = float(row["median_ms"])


def _mutate_max_summary(report: dict[str, object]) -> None:
    row = _first_row(report)
    row["max_ms"] = float(row["median_ms"])


def _mutate_recommended_threads(report: dict[str, object]) -> None:
    rec = report["gemm"][0]["recommended"]
    rec["recommended_threads"] = 1 if rec["recommended_threads"] != 1 else 2


def _mutate_best_median(report: dict[str, object]) -> None:
    rec = report["gemm"][0]["recommended"]
    rec["best_median_ms"] = float(rec["best_median_ms"]) * 1.01


def _mutate_full_core_threads(report: dict[str, object]) -> None:
    rec = report["gemm"][0]["recommended"]
    rec["full_core_threads"] = 1 if rec["full_core_threads"] != 1 else 2


def _mutate_full_core_median(report: dict[str, object]) -> None:
    rec = report["gemm"][0]["recommended"]
    rec["full_core_median_ms"] = float(rec["full_core_median_ms"]) * 1.01


def _mutate_penalty_ratio(report: dict[str, object]) -> None:
    rec = report["gemm"][0]["recommended"]
    rec["full_core_penalty_ratio"] = float(rec["full_core_penalty_ratio"]) + 1.0


def _mutate_zero_timing(report: dict[str, object]) -> None:
    row = _first_row(report)
    row["samples_ms"] = [0.0 for _ in row["samples_ms"]]
    row["min_ms"] = 0.0
    row["median_ms"] = 0.0
    row["max_ms"] = 0.0


def _mutate_duplicate_threads(report: dict[str, object]) -> None:
    recommended = int(report["gemm"][0]["recommended"]["recommended_threads"])
    report["threads"] = [recommended, recommended]


def _mutate_zero_thread(report: dict[str, object]) -> None:
    report["threads"][0] = 0


def _mutate_row_thread_duplicate(report: dict[str, object]) -> None:
    rows = report["gemm"][0]["rows"]
    rows[0]["threads"] = rows[1]["threads"]


def _mutate_row_thread_unknown(report: dict[str, object]) -> None:
    _first_row(report)["threads"] = 999


def _mutate_missing_workload(report: dict[str, object]) -> None:
    report["gemm"].pop()


def _mutate_duplicate_workload(report: dict[str, object]) -> None:
    report["gemm"][1] = copy.deepcopy(report["gemm"][0])


def _mutate_shape(report: dict[str, object]) -> None:
    shape = [19, 19, 8192]
    report["gemm"][0]["shape"] = shape
    report["gemm"][0]["rows"][0]["shape"] = list(shape)


def _mutate_grid(report: dict[str, object]) -> None:
    report["step"][0]["grid"] = 16
    report["step"][0]["cells"] = 16**3
    report["step"][0]["rows"][0]["grid"] = 16
    report["step"][0]["rows"][0]["cells"] = 16**3


def _mutate_cells(report: dict[str, object]) -> None:
    report["step"][0]["cells"] += 1


def _mutate_repeats(report: dict[str, object]) -> None:
    report["repeats"] = int(report["repeats"]) + 1


def _mutate_seed_bool(report: dict[str, object]) -> None:
    report["seed"] = True


def _mutate_git_sha(report: dict[str, object]) -> None:
    report["git_sha"] = "not-a-commit"


def _mutate_machine_class(report: dict[str, object]) -> None:
    report["machine_class"] = "secret-machine"


def _mutate_timestamp(report: dict[str, object]) -> None:
    report["generated_at"] = "2026-12-29 19:00:00"


def _mutate_duration_negative(report: dict[str, object]) -> None:
    report["duration_s"] = -1.0


def _mutate_extra_top_key(report: dict[str, object]) -> None:
    report["unexpected"] = True


def _mutate_missing_samples_key(report: dict[str, object]) -> None:
    _first_row(report).pop("samples_ms")


def _mutate_extra_row_key(report: dict[str, object]) -> None:
    _first_row(report)["unexpected"] = 1


def _mutate_recommended_extra_key(report: dict[str, object]) -> None:
    report["gemm"][0]["recommended"]["unexpected"] = 1


def _mutate_row_order(report: dict[str, object]) -> None:
    rows = report["gemm"][0]["rows"]
    rows[0], rows[1] = rows[1], rows[0]


def _mutate_full_core_threads_unknown(report: dict[str, object]) -> None:
    report["gemm"][0]["recommended"]["full_core_threads"] = 999


def _mutate_best_median_nan(report: dict[str, object]) -> None:
    report["gemm"][0]["recommended"]["best_median_ms"] = float("nan")


def _mutate_ratio_below_one(report: dict[str, object]) -> None:
    report["gemm"][0]["recommended"]["full_core_penalty_ratio"] = 0.5


def _mutate_ratio_nan(report: dict[str, object]) -> None:
    report["gemm"][0]["recommended"]["full_core_penalty_ratio"] = float("nan")


def _mutate_warmup_negative(report: dict[str, object]) -> None:
    report["warmup"] = -1


def _mutate_threads_bool(report: dict[str, object]) -> None:
    report["threads"][0] = True


def _mutate_missing_row(report: dict[str, object]) -> None:
    report["gemm"][0]["rows"].pop()


def _mutate_median_nan(report: dict[str, object]) -> None:
    _first_row(report)["median_ms"] = float("nan")


def _mutate_recommended_threads_unknown(report: dict[str, object]) -> None:
    report["gemm"][0]["recommended"]["recommended_threads"] = 999


def _mutate_samples_string(report: dict[str, object]) -> None:
    _first_row(report)["samples_ms"][0] = "1.0"


def _mutate_missing_generated_at(report: dict[str, object]) -> None:
    report.pop("generated_at")


def _mutate_duration_nan(report: dict[str, object]) -> None:
    report["duration_s"] = float("nan")


def _mutate_duration_too_small(report: dict[str, object]) -> None:
    report["duration_s"] = 1e-9


def _mutate_extra_workload(report: dict[str, object]) -> None:
    report["step"].append(copy.deepcopy(report["step"][0]))


def _mutate_missing_best_median_key(report: dict[str, object]) -> None:
    report["gemm"][0]["recommended"].pop("best_median_ms")


# name, description, mutator, expected legacy acceptance
MUTATIONS: list[tuple[str, str, Callable[[dict[str, object]], None], bool]] = [
    ("samples_value_changed", "raw sample changed without summary update", _mutate_samples_value, True),
    ("samples_empty", "raw sample list emptied", _mutate_samples_empty, True),
    ("samples_extra", "raw sample list has wrong length", _mutate_samples_extra, True),
    ("samples_negative", "raw sample is negative", _mutate_samples_negative, True),
    ("samples_nan", "raw sample is NaN", _mutate_samples_nan, True),
    ("samples_inf", "raw sample is infinity", _mutate_samples_inf, True),
    ("median_summary_changed", "median summary altered", _mutate_median_summary, True),
    ("min_summary_changed", "minimum summary altered", _mutate_min_summary, True),
    ("max_summary_changed", "maximum summary altered", _mutate_max_summary, True),
    ("recommended_threads_wrong", "recommended thread count altered", _mutate_recommended_threads, True),
    ("best_median_wrong", "best median altered", _mutate_best_median, True),
    ("full_core_threads_wrong", "full-core thread count altered", _mutate_full_core_threads, True),
    ("full_core_median_wrong", "full-core median altered", _mutate_full_core_median, True),
    ("penalty_ratio_wrong", "penalty ratio altered", _mutate_penalty_ratio, True),
    ("zero_timing", "all timings zero", _mutate_zero_timing, True),
    ("duplicate_threads", "top-level thread list duplicated", _mutate_duplicate_threads, True),
    ("zero_thread", "top-level thread count zero", _mutate_zero_thread, True),
    ("row_thread_duplicate", "row thread count duplicated", _mutate_row_thread_duplicate, True),
    ("row_thread_unknown", "row thread count absent from top-level list", _mutate_row_thread_unknown, True),
    ("missing_workload", "required workload omitted", _mutate_missing_workload, True),
    ("duplicate_workload", "required workload duplicated", _mutate_duplicate_workload, True),
    ("shape_substituted", "GEMM shape substituted", _mutate_shape, True),
    ("grid_substituted", "step grid substituted", _mutate_grid, True),
    ("cells_wrong", "step cell count inconsistent", _mutate_cells, True),
    ("repeats_wrong", "repeat count inconsistent with samples", _mutate_repeats, True),
    ("seed_bool", "seed is boolean", _mutate_seed_bool, True),
    ("git_sha_bad", "git identity malformed", _mutate_git_sha, True),
    ("machine_class_bad", "machine class outside contract", _mutate_machine_class, True),
    ("timestamp_naive", "timestamp lacks timezone", _mutate_timestamp, True),
    ("duration_negative", "duration negative", _mutate_duration_negative, True),
    ("extra_top_key", "unexpected top-level key", _mutate_extra_top_key, True),
    ("missing_samples_key", "raw sample key omitted", _mutate_missing_samples_key, True),
    ("extra_row_key", "unexpected row key", _mutate_extra_row_key, True),
    ("extra_recommended_key", "unexpected recommendation key", _mutate_recommended_extra_key, True),
    ("row_order_swapped", "rows not canonically sorted", _mutate_row_order, True),
    ("full_core_threads_unknown", "full-core thread count absent from rows", _mutate_full_core_threads_unknown, True),
    ("best_median_nan", "best median is NaN", _mutate_best_median_nan, True),
    ("ratio_below_one", "penalty ratio below one", _mutate_ratio_below_one, False),
    ("ratio_nan", "penalty ratio is NaN", _mutate_ratio_nan, False),
    ("warmup_negative", "warmup count negative", _mutate_warmup_negative, False),
    ("threads_bool", "thread count is boolean", _mutate_threads_bool, False),
    ("missing_row", "required thread row omitted", _mutate_missing_row, False),
    ("median_nan", "median summary is NaN", _mutate_median_nan, False),
    ("recommended_threads_unknown", "recommended thread count absent from report", _mutate_recommended_threads_unknown, False),
    ("samples_string", "raw sample is a string", _mutate_samples_string, True),
    ("missing_generated_at", "timestamp key omitted", _mutate_missing_generated_at, True),
    ("duration_nan", "duration is NaN", _mutate_duration_nan, True),
    ("duration_too_small", "duration below sequential minimum work", _mutate_duration_too_small, True),
    ("extra_workload", "unexpected extra workload", _mutate_extra_workload, True),
    ("missing_best_median_key", "best median key omitted", _mutate_missing_best_median_key, True),
]


def _exception_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def audit_report(
    report: object,
    *,
    run_mutations: bool = True,
    legacy_validator: Callable[[object], None] | None = None,
    legacy_source_sha256: str | None = None,
) -> dict[str, object]:
    """Audit a report, optionally probing a legacy validator on all mutations."""
    result: dict[str, object] = {
        "schema": AUDIT_SCHEMA_VERSION,
        "report_sha256": _canonical_sha256(report),
        "baseline": {},
        "mutation_summary": {
            "total": len(MUTATIONS) if run_mutations else 0,
            "caught": 0,
            "survived": 0,
            "crashes": 0,
        },
        "mutations": [],
        "legacy_probe": {
            "status": "NOT_RUN" if legacy_validator is None else "FAIL",
            "source_sha256": legacy_source_sha256,
            "false_pass_count": 0,
            "expected_false_pass_count": sum(item[3] for item in MUTATIONS),
            "mismatch_count": 0,
            "minimum_false_passes": 12,
        },
        "overall": "FAIL",
    }
    try:
        metrics = validate_report(report)
        result["baseline"] = {"status": "PASS", "metrics": metrics}
    except Exception as exc:  # noqa: BLE001 - audit must record, not crash
        result["baseline"] = {"status": "INVALID", "error": _exception_text(exc)}

    if run_mutations:
        mutation_rows: list[dict[str, object]] = []
        legacy_accept_count = 0
        legacy_mismatch_count = 0
        for name, description, mutator, legacy_expected in MUTATIONS:
            broken = copy.deepcopy(report)
            try:
                mutator(broken)
            except Exception as exc:  # noqa: BLE001
                strict_status = "MUTATOR_CRASH"
                strict_error = _exception_text(exc)
            else:
                try:
                    validate_report(broken)
                except ContractError as exc:
                    strict_status = "INVALID"
                    strict_error = str(exc)
                except Exception as exc:  # noqa: BLE001
                    strict_status = "AUDIT_CRASH"
                    strict_error = _exception_text(exc)
                else:
                    strict_status = "SURVIVED"
                    strict_error = ""
            legacy_status = "NOT_RUN"
            legacy_error = ""
            if legacy_validator is not None:
                try:
                    legacy_validator(broken)
                except Exception as exc:  # noqa: BLE001
                    legacy_status = "REJECT"
                    legacy_error = _exception_text(exc)
                else:
                    legacy_status = "ACCEPT"
                    legacy_accept_count += 1
                if (legacy_status == "ACCEPT") != legacy_expected:
                    legacy_mismatch_count += 1
            mutation_rows.append(
                {
                    "name": name,
                    "description": description,
                    "strict_status": strict_status,
                    "strict_error": strict_error,
                    "legacy_status": legacy_status,
                    "legacy_expected_accept": legacy_expected,
                    "legacy_error": legacy_error,
                }
            )
        summary = result["mutation_summary"]
        summary["caught"] = sum(row["strict_status"] == "INVALID" for row in mutation_rows)
        summary["survived"] = sum(row["strict_status"] == "SURVIVED" for row in mutation_rows)
        summary["crashes"] = sum(
            row["strict_status"] in {"MUTATOR_CRASH", "AUDIT_CRASH"} for row in mutation_rows
        )
        result["mutations"] = mutation_rows
        if legacy_validator is not None:
            probe = result["legacy_probe"]
            probe["false_pass_count"] = legacy_accept_count
            probe["mismatch_count"] = legacy_mismatch_count
            probe["status"] = (
                "PASS"
                if legacy_accept_count >= int(probe["minimum_false_passes"])
                and legacy_mismatch_count == 0
                else "FAIL"
            )

    baseline_pass = result["baseline"]["status"] == "PASS"
    mutation_pass = not run_mutations or (
        result["mutation_summary"]["caught"] == len(MUTATIONS)
        and result["mutation_summary"]["survived"] == 0
        and result["mutation_summary"]["crashes"] == 0
    )
    legacy_pass = legacy_validator is None or result["legacy_probe"]["status"] == "PASS"
    result["overall"] = "PASS" if baseline_pass and mutation_pass and legacy_pass else "FAIL"
    return result


def _load_legacy_validator(path: Path) -> tuple[Callable[[object], None], str]:
    source = path.read_bytes()
    module = types.ModuleType("t12_legacy_probe")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102 - explicit opt-in probe
    validator = getattr(module, "_validate_report", None)
    if not callable(validator):
        raise ValueError("legacy source does not define callable _validate_report")
    return validator, hashlib.sha256(source).hexdigest()


def _render_markdown(result: dict[str, object]) -> str:
    baseline = result["baseline"]
    summary = result["mutation_summary"]
    probe = result["legacy_probe"]
    lines = [
        "# T12 thread-scaling report contract audit",
        "",
        f"- Overall: **{result['overall']}**",
        f"- Report SHA-256: `{result['report_sha256']}`",
        f"- Baseline: **{baseline['status']}**",
        f"- Mutations caught: **{summary['caught']}/{summary['total']}**",
        f"- Mutations survived: **{summary['survived']}**",
        f"- Audit crashes: **{summary['crashes']}**",
        f"- Legacy false passes: **{probe['false_pass_count']}** "
        f"(expected {probe['expected_false_pass_count']}; minimum {probe['minimum_false_passes']})",
        f"- Legacy probe: **{probe['status']}**",
        "",
        "## Independently recomputed baseline metrics",
        "",
    ]
    if baseline["status"] == "PASS":
        metrics = baseline["metrics"]
        lines.extend(
            [
                "| Metric | Value |",
                "|---|---:|",
                f"| Workloads | {metrics['workload_count']} |",
                f"| Rows | {metrics['row_count']} |",
                f"| Raw samples | {metrics['sample_count']} |",
                f"| Recomputed values | {metrics['recomputed_value_count']} |",
                f"| Maximum relative error | {metrics['max_recompute_relative_error']:.3e} |",
                f"| Minimum sequential duration (s) | {metrics['minimum_duration_s']:.6f} |",
            ]
        )
    else:
        lines.append(f"Baseline error: `{baseline.get('error', '')}`")
    lines.extend(
        [
            "",
            "## Mutation results",
            "",
            "| Mutation | Strict | Legacy | Expected legacy accept |",
            "|---|---|---|---:|",
        ]
    )
    for row in result["mutations"]:
        lines.append(
            f"| `{row['name']}` | {row['strict_status']} | {row['legacy_status']} | "
            f"{row['legacy_expected_accept']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "The audit establishes internal report consistency only. It does not establish "
            "that a thread count is optimal on another machine, that the benchmark was "
            "CPU-affinity bound, or that a performance difference is statistically significant.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--legacy-source", type=Path)
    parser.add_argument("--no-mutations", action="store_true")
    args = parser.parse_args(argv)

    report = load_report(args.report)
    legacy_validator = None
    legacy_sha = None
    if args.legacy_source is not None:
        legacy_validator, legacy_sha = _load_legacy_validator(args.legacy_source)
    result = audit_report(
        report,
        run_mutations=not args.no_mutations,
        legacy_validator=legacy_validator,
        legacy_source_sha256=legacy_sha,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_render_markdown(result), encoding="utf-8")
    print(f"{result['overall']}: {args.out}")
    return 0 if result["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
