#!/usr/bin/env python3
"""Witness-aware fail-closed audit for T12 thread-scaling reports.

The runtime benchmark records a scalar output witness for every timed call.
This auditor validates that witness metadata independently from the benchmark's
own report validator: exact key sets, call counts, tolerance constants, index
types, tensor bounds, GEMM row consistency, and step separation.  It also
recomputes all timing summaries and recommendations from raw samples.

A predeclared mutation catalogue records which witness faults the benchmark's
legacy validator falsely accepts.  A second probe records the compatibility
failure of the older strict report auditor, whose exact-key contract predates
the witness field.  The audit is content-addressed by benchmark, report, and
probe SHA-256 so ``--check`` can reject stale or substituted evidence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"
DEFAULT_OLD_AUDITOR = ROOT / "tools" / "theme-siteadapt-1229-1933-33_t12_report_audit.py"

SCHEMA_VERSION = "tensorlbm.siteadapt.t12.thread_scale.v1"
AUDIT_SCHEMA_VERSION = "tensorlbm.siteadapt.t12.witness_report_audit.v1"
REL_TOL = 1e-12
WITNESS_RTOL = 1e-12
WITNESS_ATOL = 1e-15
MIN_STEP_SEPARATION = 1e-12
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
GEMM_ROW_KEYS = {
    "shape",
    "threads",
    "median_ms",
    "min_ms",
    "max_ms",
    "samples_ms",
    "witness",
}
STEP_ROW_KEYS = {
    "grid",
    "cells",
    "threads",
    "median_ms",
    "min_ms",
    "max_ms",
    "samples_ms",
    "witness",
}
GEMM_WITNESS_KEYS = {
    "kind",
    "input_index",
    "output_index",
    "calls",
    "rtol",
    "atol",
}
STEP_WITNESS_KEYS = GEMM_WITNESS_KEYS | {"separation"}
RECOMMENDED_KEYS = {
    "recommended_threads",
    "best_median_ms",
    "full_core_threads",
    "full_core_median_ms",
    "full_core_penalty_ratio",
}


class ContractError(ValueError):
    """A report violates the strict witness-aware T12 contract."""


def _fail(path: str, message: str) -> None:
    raise ContractError(f"{path}: {message}")


def _exact_keys(value: object, expected: set[str], path: str) -> dict[str, object]:
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        _fail(path, f"unexpected key set (missing={missing}, extra={extra})")
    return value


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _positive_int(value: object, path: str) -> int:
    if not _is_int(value) or int(value) < 1:
        _fail(path, "must be a positive integer")
    return int(value)


def _nonnegative_int(value: object, path: str) -> int:
    if not _is_int(value) or int(value) < 0:
        _fail(path, "must be a non-negative integer")
    return int(value)


def _positive_finite(value: object, path: str) -> float:
    if not _is_finite_number(value) or float(value) <= 0.0:
        _fail(path, "must be a finite positive number")
    return float(value)


def _nonnegative_finite(value: object, path: str) -> float:
    if not _is_finite_number(value) or float(value) < 0.0:
        _fail(path, "must be a finite non-negative number")
    return float(value)


def _close(actual: object, expected: float, path: str, errors: list[float]) -> float:
    value = _positive_finite(actual, path)
    if not math.isclose(value, expected, rel_tol=REL_TOL, abs_tol=0.0):
        _fail(path, f"expected {expected!r}, got {value!r}")
    error = abs(value - expected) / abs(expected)
    errors.append(error)
    return error


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_sha256(value: object) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return _sha256_bytes(text.encode("utf-8"))


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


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


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load {_rel(path)}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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


def _validate_index_pair(value: object, path: str) -> list[int]:
    if not isinstance(value, list) or len(value) != 2:
        _fail(path, "must be a two-element integer array")
    return [_nonnegative_int(item, f"{path}[{index}]") for index, item in enumerate(value)]


def _validate_witness(
    value: object,
    *,
    section: str,
    identity: dict[str, object],
    expected_calls: int,
    path: str,
) -> int:
    expected_keys = GEMM_WITNESS_KEYS if section == "gemm" else STEP_WITNESS_KEYS
    witness = _exact_keys(value, expected_keys, path)
    if witness["kind"] != "scalar_output":
        _fail(f"{path}.kind", "must be 'scalar_output'")
    calls = _positive_int(witness["calls"], f"{path}.calls")
    if calls != expected_calls:
        _fail(f"{path}.calls", f"expected {expected_calls}, got {calls}")
    rtol = _positive_finite(witness["rtol"], f"{path}.rtol")
    atol = _nonnegative_finite(witness["atol"], f"{path}.atol")
    if rtol != WITNESS_RTOL:
        _fail(f"{path}.rtol", f"must equal {WITNESS_RTOL!r}")
    if atol != WITNESS_ATOL:
        _fail(f"{path}.atol", f"must equal {WITNESS_ATOL!r}")

    if section == "gemm":
        shape = identity["shape"]
        assert isinstance(shape, list)
        m, k, n = (int(v) for v in shape)
        input_index = _validate_index_pair(witness["input_index"], f"{path}.input_index")
        output_index = _validate_index_pair(witness["output_index"], f"{path}.output_index")
        if input_index[0] >= m or input_index[1] >= k:
            _fail(f"{path}.input_index", "index is outside the input matrix")
        if output_index[0] >= m or output_index[1] >= n:
            _fail(f"{path}.output_index", "index is outside the output matrix")
        if output_index[0] != input_index[0]:
            _fail(f"{path}.output_index", "output row must match the witnessed input row")
        return len(expected_keys)

    cells = int(identity["cells"])
    input_index = _nonnegative_int(witness["input_index"], f"{path}.input_index")
    output_index = _nonnegative_int(witness["output_index"], f"{path}.output_index")
    if input_index >= 19 * cells:
        _fail(f"{path}.input_index", "index is outside the distribution field")
    if output_index >= 19 * cells:
        _fail(f"{path}.output_index", "index is outside the distribution field")
    separation = _positive_finite(witness["separation"], f"{path}.separation")
    if separation <= MIN_STEP_SEPARATION:
        _fail(f"{path}.separation", f"must exceed {MIN_STEP_SEPARATION!r}")
    return len(expected_keys)


def _validate_samples(row: dict[str, object], repeats: int, path: str) -> list[float]:
    samples = row["samples_ms"]
    if not isinstance(samples, list):
        _fail(f"{path}.samples_ms", "must be an array")
    if len(samples) != repeats:
        _fail(f"{path}.samples_ms", f"must contain exactly repeats={repeats} values")
    return [
        _positive_finite(value, f"{path}.samples_ms[{index}]")
        for index, value in enumerate(samples)
    ]


def _validate_row(
    row: object,
    *,
    path: str,
    row_keys: set[str],
    identity: dict[str, object],
    threads: list[int],
    repeats: int,
    warmup: int,
    errors: list[float],
) -> tuple[dict[str, object], int]:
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
    section = "gemm" if "shape" in identity else "step"
    witness_fields = _validate_witness(
        row["witness"],
        section=section,
        identity=identity,
        expected_calls=warmup + repeats,
        path=f"{path}.witness",
    )
    return row, witness_fields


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
    recommended_threads = _positive_int(
        rec["recommended_threads"], f"{path}.recommended_threads"
    )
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
) -> dict[str, int | float]:
    row_count = 0
    sample_count = 0
    witness_count = 0
    witness_field_count = 0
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
        for workload_index, (workload, identity) in enumerate(
            zip(workloads, expected_identities)
        ):
            path = f"{section}[{workload_index}]"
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
                checked_row, witness_fields = _validate_row(
                    row,
                    path=f"{path}.rows[{row_index}]",
                    row_keys=row_keys,
                    identity=identity,
                    threads=threads,
                    repeats=repeats,
                    warmup=warmup,
                    errors=errors,
                )
                checked_rows.append(checked_row)
                witness_count += 1
                witness_field_count += witness_fields
            row_threads = [int(row["threads"]) for row in checked_rows]
            if row_threads != sorted(threads):
                _fail(f"{path}.rows", "threads must be unique, complete, and sorted ascending")
            _validate_recommendation(
                workload["recommended"], checked_rows, f"{path}.recommended", errors
            )
            row_count += len(checked_rows)
            sample_count += sum(len(row["samples_ms"]) for row in checked_rows)
            minimum_work_ms += sum(
                (warmup + repeats) * float(row["min_ms"]) for row in checked_rows
            )
    return {
        "workload_count": len(EXPECTED_GEMM_SHAPES) + len(EXPECTED_GRIDS),
        "row_count": row_count,
        "sample_count": sample_count,
        "witness_count": witness_count,
        "witness_field_count": witness_field_count,
        "minimum_duration_s": minimum_work_ms / 1e3,
    }


def validate_report(report: object) -> dict[str, object]:
    """Validate a report and return independently recomputed metrics."""
    report = _exact_keys(report, TOP_KEYS, "report")
    _validate_identity(report)
    threads = _validate_threads(report)
    repeats = _positive_int(report["repeats"], "repeats")
    warmup = _nonnegative_int(report["warmup"], "warmup")
    if not _is_int(report["seed"]):
        _fail("seed", "must be an integer")
    errors: list[float] = []
    metrics = _validate_workloads(report, threads, repeats, warmup, errors)
    duration_s = float(report["duration_s"])
    minimum_duration_s = float(metrics["minimum_duration_s"])
    if duration_s < minimum_duration_s:
        _fail(
            "duration_s",
            f"must be >= sequential minimum work {minimum_duration_s!r} seconds",
        )
    metrics["max_recompute_relative_error"] = max(errors, default=0.0)
    return metrics


def _first_gemm_row(report: dict[str, object]) -> dict[str, object]:
    return report["gemm"][0]["rows"][0]  # type: ignore[index]


def _first_step_row(report: dict[str, object]) -> dict[str, object]:
    return report["step"][0]["rows"][0]  # type: ignore[index]


def _mutate_gemm_witness_missing(report: dict[str, object]) -> None:
    _first_gemm_row(report).pop("witness")


def _mutate_gemm_witness_kind(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["kind"] = "noop"


def _mutate_gemm_witness_calls(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["calls"] = 999


def _mutate_gemm_witness_calls_bool(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["calls"] = True


def _mutate_gemm_witness_input_type(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["input_index"] = "0,0"


def _mutate_gemm_witness_input_negative(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["input_index"][0] = -1


def _mutate_gemm_witness_input_oob(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["input_index"][1] = 19


def _mutate_gemm_witness_output_type(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["output_index"] = 0


def _mutate_gemm_witness_output_negative(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["output_index"][1] = -1


def _mutate_gemm_witness_output_oob(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["output_index"][1] = 4096


def _mutate_gemm_witness_row_mismatch(report: dict[str, object]) -> None:
    witness = _first_gemm_row(report)["witness"]
    witness["output_index"][0] = (int(witness["input_index"][0]) + 1) % 19


def _mutate_gemm_witness_rtol_loose(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["rtol"] = 1e-3


def _mutate_gemm_witness_atol_negative(report: dict[str, object]) -> None:
    _first_gemm_row(report)["witness"]["atol"] = -1e-15


def _mutate_step_witness_missing_separation(report: dict[str, object]) -> None:
    _first_step_row(report)["witness"].pop("separation")


def _mutate_step_witness_separation_zero(report: dict[str, object]) -> None:
    _first_step_row(report)["witness"]["separation"] = 0.0


def _mutate_step_witness_input_oob(report: dict[str, object]) -> None:
    row = _first_step_row(report)
    row["witness"]["input_index"] = 19 * int(row["cells"])


MUTATIONS: list[
    tuple[str, str, Callable[[dict[str, object]], None], bool]
] = [
    (
        "gemm_witness_missing",
        "GEMM row has no witness object",
        _mutate_gemm_witness_missing,
        True,
    ),
    (
        "gemm_witness_kind",
        "GEMM witness kind is not scalar_output",
        _mutate_gemm_witness_kind,
        True,
    ),
    (
        "gemm_witness_calls",
        "GEMM witness call count is wrong",
        _mutate_gemm_witness_calls,
        True,
    ),
    (
        "gemm_witness_calls_bool",
        "GEMM witness call count uses bool coercion",
        _mutate_gemm_witness_calls_bool,
        True,
    ),
    (
        "gemm_witness_input_type",
        "GEMM witness input index has the wrong type",
        _mutate_gemm_witness_input_type,
        True,
    ),
    (
        "gemm_witness_input_negative",
        "GEMM witness input index is negative",
        _mutate_gemm_witness_input_negative,
        True,
    ),
    (
        "gemm_witness_input_oob",
        "GEMM witness input index is outside the matrix",
        _mutate_gemm_witness_input_oob,
        True,
    ),
    (
        "gemm_witness_output_type",
        "GEMM witness output index has the wrong type",
        _mutate_gemm_witness_output_type,
        True,
    ),
    (
        "gemm_witness_output_negative",
        "GEMM witness output index is negative",
        _mutate_gemm_witness_output_negative,
        True,
    ),
    (
        "gemm_witness_output_oob",
        "GEMM witness output index is outside the matrix",
        _mutate_gemm_witness_output_oob,
        True,
    ),
    (
        "gemm_witness_row_mismatch",
        "GEMM witness output row differs from the input row",
        _mutate_gemm_witness_row_mismatch,
        True,
    ),
    (
        "gemm_witness_rtol_loose",
        "GEMM witness relative tolerance is loosened",
        _mutate_gemm_witness_rtol_loose,
        True,
    ),
    (
        "gemm_witness_atol_negative",
        "GEMM witness absolute tolerance is negative",
        _mutate_gemm_witness_atol_negative,
        True,
    ),
    (
        "step_witness_missing_separation",
        "step witness omits separation",
        _mutate_step_witness_missing_separation,
        True,
    ),
    (
        "step_witness_separation_zero",
        "step witness separation is zero",
        _mutate_step_witness_separation_zero,
        True,
    ),
    (
        "step_witness_input_oob",
        "step witness input index is outside the field",
        _mutate_step_witness_input_oob,
        True,
    ),
]


def serialization_controls(report: dict[str, object]) -> list[tuple[str, dict[str, object]]]:
    """Return six legal JSON serializations of the same report object."""
    variants = [
        ("canonical", copy.deepcopy(report)),
        (
            "compact",
            json.loads(json.dumps(report, separators=(",", ":"), allow_nan=False)),
        ),
        (
            "sorted_keys",
            json.loads(json.dumps(report, sort_keys=True, allow_nan=False)),
        ),
        (
            "indent_two",
            json.loads(json.dumps(report, indent=2, allow_nan=False)),
        ),
        (
            "ensure_ascii",
            json.loads(json.dumps(report, ensure_ascii=True, allow_nan=False)),
        ),
        (
            "trailing_newline",
            json.loads(json.dumps(report, indent=2, allow_nan=False) + "\n"),
        ),
    ]
    return variants


def _load_legacy_validator(path: Path) -> tuple[Callable[[object], None], str]:
    module = _load_module("_t12_witness_legacy", path)
    validator = getattr(module, "_validate_report", None)
    if not callable(validator):
        raise RuntimeError("benchmark source does not define callable _validate_report")
    return validator, _sha256_file(path)


def _old_auditor_baseline_status(path: Path, report: dict[str, object]) -> dict[str, object]:
    module = _load_module("_t12_witness_old_auditor", path)
    validator = getattr(module, "validate_report", None)
    if not callable(validator):
        raise RuntimeError("older auditor does not define callable validate_report")
    try:
        validator(report)
    except Exception as exc:  # noqa: BLE001 - the audit records the exact failure class
        return {
            "path": _rel(path),
            "sha256": _sha256_file(path),
            "baseline_status": "REJECTED",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return {
        "path": _rel(path),
        "sha256": _sha256_file(path),
        "baseline_status": "ACCEPTED",
        "error_type": None,
        "error": None,
    }


def audit_report(
    report: object,
    *,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    old_auditor_path: Path = DEFAULT_OLD_AUDITOR,
    run_mutations: bool = True,
) -> dict[str, object]:
    """Run the witness-aware audit and return deterministic evidence."""
    if not isinstance(report, dict):
        raise ContractError("report: must be an object")
    benchmark_path = benchmark_path.resolve()
    old_auditor_path = old_auditor_path.resolve()
    legacy_validator, benchmark_sha = _load_legacy_validator(benchmark_path)
    stale_auditor = _old_auditor_baseline_status(old_auditor_path, report)

    try:
        metrics = validate_report(report)
        baseline: dict[str, object] = {"status": "PASS", "metrics": metrics}
    except ContractError as exc:
        baseline = {"status": "INVALID", "error": str(exc)}
        metrics = {}

    controls: list[dict[str, object]] = []
    if baseline["status"] == "PASS":
        for name, variant in serialization_controls(report):
            try:
                validate_report(variant)
            except ContractError as exc:
                controls.append({"name": name, "status": "REJECTED", "error": str(exc)})
            else:
                controls.append({"name": name, "status": "ACCEPTED"})

    mutation_rows: list[dict[str, object]] = []
    if run_mutations and baseline["status"] == "PASS":
        for name, description, mutator, legacy_expected in MUTATIONS:
            broken = copy.deepcopy(report)
            try:
                mutator(broken)
            except Exception as exc:  # noqa: BLE001 - mutator failures are evidence
                mutation_rows.append(
                    {
                        "name": name,
                        "description": description,
                        "strict_status": "MUTATOR_CRASH",
                        "strict_error": f"{type(exc).__name__}: {exc}",
                        "legacy_status": "NOT_RUN",
                        "legacy_expected_accept": legacy_expected,
                    }
                )
                continue
            try:
                validate_report(broken)
            except ContractError as exc:
                strict_status = "REJECTED"
                strict_error = str(exc)
            except Exception as exc:  # noqa: BLE001 - audit crashes are counted separately
                strict_status = "AUDIT_CRASH"
                strict_error = f"{type(exc).__name__}: {exc}"
            else:
                strict_status = "SURVIVED"
                strict_error = None
            try:
                legacy_validator(broken)
            except Exception as exc:  # noqa: BLE001 - legacy rejection is recorded verbatim
                legacy_status = "REJECTED"
                legacy_error = f"{type(exc).__name__}: {exc}"
            else:
                legacy_status = "ACCEPTED"
                legacy_error = None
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

    total = len(mutation_rows)
    caught = sum(row["strict_status"] == "REJECTED" for row in mutation_rows)
    survived = sum(row["strict_status"] == "SURVIVED" for row in mutation_rows)
    crashes = sum(
        row["strict_status"] in {"MUTATOR_CRASH", "AUDIT_CRASH"}
        for row in mutation_rows
    )
    legacy_accepts = sum(row["legacy_status"] == "ACCEPTED" for row in mutation_rows)
    legacy_mismatches = sum(
        row["legacy_status"] != ("ACCEPTED" if row["legacy_expected_accept"] else "REJECTED")
        for row in mutation_rows
    )
    controls_accepted = sum(row["status"] == "ACCEPTED" for row in controls)
    stale_rejected = stale_auditor["baseline_status"] == "REJECTED"
    mutation_pass = (not run_mutations) or (
        total == len(MUTATIONS)
        and caught == total
        and survived == 0
        and crashes == 0
        and legacy_accepts == len(MUTATIONS)
        and legacy_mismatches == 0
    )
    overall = (
        baseline["status"] == "PASS"
        and mutation_pass
        and controls_accepted == 6
        and stale_rejected
    )
    return {
        "schema": AUDIT_SCHEMA_VERSION,
        "probe": {"path": _rel(Path(__file__).resolve()), "sha256": _sha256_file(Path(__file__).resolve())},
        "benchmark": {"path": _rel(benchmark_path), "sha256": benchmark_sha},
        "report_sha256": _canonical_sha256(report),
        "contract": {
            "witness_kind": "scalar_output",
            "rtol": WITNESS_RTOL,
            "atol": WITNESS_ATOL,
            "minimum_step_separation": MIN_STEP_SEPARATION,
            "mutation_count": len(MUTATIONS),
            "serialization_control_count": 6,
        },
        "baseline": baseline,
        "legacy_probe": {
            "source_sha256": benchmark_sha,
            "false_pass_count": legacy_accepts,
            "expected_false_pass_count": len(MUTATIONS),
            "mismatch_count": legacy_mismatches,
            "status": (
                "NOT_RUN"
                if not run_mutations
                else ("PASS" if legacy_accepts == len(MUTATIONS) and legacy_mismatches == 0 else "FAIL")
            ),
        },
        "stale_auditor": stale_auditor,
        "serialization_controls": controls,
        "mutations": mutation_rows,
        "mutation_summary": {
            "total": total,
            "caught": caught,
            "survived": survived,
            "crashes": crashes,
            "legacy_false_passes": legacy_accepts,
            "legacy_mismatches": legacy_mismatches,
            "serialization_controls_accepted": controls_accepted,
        },
        "overall": "PASS" if overall else "FAIL",
    }


def check_audit(
    stored: object,
    report: object,
    *,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    old_auditor_path: Path = DEFAULT_OLD_AUDITOR,
) -> bool:
    """Recompute the full audit and require exact content equality."""
    expected = audit_report(
        report,
        benchmark_path=benchmark_path,
        old_auditor_path=old_auditor_path,
        run_mutations=True,
    )
    return stored == expected and expected["overall"] == "PASS"


def _render_markdown(result: dict[str, object]) -> str:
    baseline = result["baseline"]
    summary = result["mutation_summary"]
    legacy = result["legacy_probe"]
    stale = result["stale_auditor"]
    lines = [
        "# T12 witness-aware report audit",
        "",
        f"- Overall contract audit: **{result['overall']}**",
        f"- Report SHA-256: `{result['report_sha256']}`",
        f"- Benchmark SHA-256: `{result['benchmark']['sha256']}`",
        f"- Probe SHA-256: `{result['probe']['sha256']}`",
        f"- Baseline: **{baseline['status']}**",
        "",
        "## Baseline metrics",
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
                f"| Witnesses | {metrics['witness_count']} |",
                f"| Witness fields checked | {metrics['witness_field_count']} |",
                f"| Maximum recompute relative error | {metrics['max_recompute_relative_error']:.3e} |",
                f"| Sequential minimum work (s) | {metrics['minimum_duration_s']:.6f} |",
            ]
        )
    else:
        lines.append(f"Baseline error: `{baseline.get('error', '')}`")
    lines.extend(
        [
            "",
            "## Legacy and compatibility probes",
            "",
            f"- Legacy benchmark false passes: **{legacy['false_pass_count']}/{legacy['expected_false_pass_count']}**",
            f"- Legacy expectation mismatches: **{legacy['mismatch_count']}**",
            f"- Older strict auditor baseline: **{stale['baseline_status']}**",
            f"- Older strict auditor error: `{stale['error']}`",
            f"- Legal serialization controls accepted: **{summary['serialization_controls_accepted']}/6**",
            "",
            "## Mutation results",
            "",
            "| Mutation | Strict | Legacy |",
            "|---|---|---|",
        ]
    )
    for row in result["mutations"]:
        lines.append(f"| `{row['name']}` | {row['strict_status']} | {row['legacy_status']} |")
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "This audit establishes internal report and witness consistency only. It does not establish "
            "that a thread count is optimal on another runner, that a performance difference is "
            "statistically significant, or that any physical engineering target has been met.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--old-auditor", type=Path, default=DEFAULT_OLD_AUDITOR)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--no-mutations", action="store_true")
    args = parser.parse_args(argv)

    report = load_report(args.report)
    if args.check is not None:
        stored = load_report(args.check)
        ok = check_audit(
            stored,
            report,
            benchmark_path=args.benchmark,
            old_auditor_path=args.old_auditor,
        )
        print(f"{'PASS' if ok else 'FAIL'}: {args.check}")
        return 0 if ok else 1

    if args.out is None:
        parser.error("--out is required unless --check is used")
    result = audit_report(
        report,
        benchmark_path=args.benchmark,
        old_auditor_path=args.old_auditor,
        run_mutations=not args.no_mutations,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_render_markdown(result), encoding="utf-8")
    print(f"{result['overall']}: {args.out}")
    return 0 if result["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
