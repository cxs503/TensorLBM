#!/usr/bin/env python3
"""Fail-closed evidence validator for the SME FP64 GEMM benchmark.

The validator deliberately recomputes every derived quantity from raw samples or
worker records.  It does not import the benchmark implementation, so a changed
summary field cannot validate itself.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, NamedTuple

SCHEMA_VERSION = "theme-siteadapt-1229-2004-60/v1"
REL_TOL = 1e-12
ABS_TOL = 1e-15
MAX_RELATIVE_ERROR = 1e-12

FULL_SHAPES = (
    (19, 19, 4096),
    (27, 19, 4096),
    (19, 19, 65536),
    (27, 19, 65536),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
)
SMOKE_SHAPES = ((19, 19, 257), (27, 19, 257), (64, 64, 64))
ROUTES = ("portable", "torch_wheel", "sme", "system_blas")

TOP_REQUIRED = {
    "memory",
    "full_threads",
    "torch_version",
    "platform",
    "micro",
    "app",
}
TOP_JOB_FIELDS = {"job_id", "cpus", "waited_s", "wall_s", "rc"}
TOP_ALLOWED = TOP_REQUIRED | TOP_JOB_FIELDS | {"requested_cpus"}

MICRO_KEYS = {"kind", "threads", "repeats", "warmup", "kernel", "system_blas_error", "rows"}
MICRO_AVAILABLE_KEYS = {
    "shape",
    "route",
    "threads",
    "available",
    "relative_max_error",
    "gflops",
    "min_traffic_gb_s",
    "median_s",
    "min_s",
    "max_s",
    "samples_s",
}
MICRO_UNAVAILABLE_KEYS = {"shape", "route", "threads", "available", "error"}
KERNEL_KEYS = {"enabled", "available", "vector_lanes", "native_info", "features", "error"}
FEATURE_KEYS = {
    "machine",
    "cpuinfo_sve",
    "cpuinfo_sme",
    "auxv_sve",
    "auxv_sme",
    "auxv_error",
    "available",
    "reasons",
}

APP_KEYS = {
    "kind",
    "tag",
    "L",
    "P",
    "grid",
    "cells",
    "steps",
    "warmup",
    "threads_per_worker",
    "dtype",
    "enabled",
    "sme_available",
    "ms_per_step_max",
    "ms_per_step_mean",
    "ms_min",
    "finite",
    "native_calls",
    "fallback_calls",
    "setup_s_max",
    "wall_s",
    "peak_rss_gb",
    "memory",
    "requested_cpus",
    "workers",
}
WORKER_KEYS = {
    "rank",
    "ms_per_step",
    "ms_min",
    "ms_max",
    "samples_s",
    "threads",
    "cpus",
    "nzl",
    "z0",
    "setup_s",
    "finite",
    "native_calls",
    "fallback_calls",
}
MEMORY_KEYS = {"mem_total_kb", "memory_batch", "affinity_cpus"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _positive_int(value: Any) -> bool:
    return _is_int(value) and value > 0


def _nonnegative_int(value: Any) -> bool:
    return _is_int(value) and value >= 0


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _exact_keys(value: Any, expected: set[str], path: str) -> dict[str, Any]:
    _require(type(value) is dict, f"{path} must be an object")
    _require(set(value) == expected, f"{path} fields must be exactly {sorted(expected)}")
    return value


def _close(actual: Any, expected: float, path: str) -> None:
    _require(_is_number(actual), f"{path} must be a finite number")
    _require(
        math.isclose(float(actual), float(expected), rel_tol=REL_TOL, abs_tol=ABS_TOL),
        f"{path} is inconsistent with raw evidence",
    )


def _validate_memory(value: Any, path: str) -> dict[str, Any]:
    memory = _exact_keys(value, MEMORY_KEYS, path)
    total = memory["mem_total_kb"]
    _require(_positive_int(total), f"{path}.mem_total_kb must be a positive integer")
    expected_batch = "slow" if total >= 580_000_000 else "fast" if total >= 500_000_000 else "other"
    _require(memory["memory_batch"] == expected_batch, f"{path}.memory_batch is inconsistent")
    _require(_positive_int(memory["affinity_cpus"]), f"{path}.affinity_cpus must be positive")
    return memory


def _validate_kernel(value: Any, path: str) -> dict[str, Any]:
    kernel = _exact_keys(value, KERNEL_KEYS, path)
    _require(type(kernel["enabled"]) is bool, f"{path}.enabled must be boolean")
    _require(type(kernel["available"]) is bool, f"{path}.available must be boolean")
    for key in ("vector_lanes", "native_info"):
        _require(
            kernel[key] is None or _positive_int(kernel[key]),
            f"{path}.{key} must be a positive integer or null",
        )
    _require(
        kernel["error"] is None or _nonempty_string(kernel["error"]),
        f"{path}.error must be null or a non-empty string",
    )
    features = _exact_keys(kernel["features"], FEATURE_KEYS, f"{path}.features")
    _require(_nonempty_string(features["machine"]), f"{path}.features.machine")
    for key in ("cpuinfo_sve", "cpuinfo_sme", "auxv_sve", "auxv_sme", "available"):
        _require(type(features[key]) is bool, f"{path}.features.{key} must be boolean")
    _require(
        features["auxv_error"] is None or _nonempty_string(features["auxv_error"]),
        f"{path}.features.auxv_error",
    )
    _require(type(features["reasons"]) is list, f"{path}.features.reasons must be a list")
    _require(
        all(_nonempty_string(reason) for reason in features["reasons"]),
        f"{path}.features.reasons entries",
    )
    if kernel["available"]:
        _require(kernel["enabled"], f"{path}.available requires enabled")
        _require(features["available"], f"{path}.available requires features.available")
        _require(kernel["vector_lanes"] == 8, f"{path}.vector_lanes must be 8 when available")
        _require(_positive_int(kernel["native_info"]), f"{path}.native_info when available")
        _require(kernel["error"] is None, f"{path}.error must be null when available")
    else:
        _require(kernel["vector_lanes"] is None, f"{path}.vector_lanes must be null when unavailable")
        _require(kernel["native_info"] is None, f"{path}.native_info must be null when unavailable")
        _require(_nonempty_string(kernel["error"]), f"{path}.error is required when unavailable")
    return kernel


def _validate_shape(value: Any, path: str) -> tuple[int, int, int]:
    _require(type(value) is list and len(value) == 3, f"{path} must contain three integers")
    _require(all(_positive_int(item) for item in value), f"{path} entries must be positive integers")
    return tuple(value)


def _validate_samples(value: Any, count: int, path: str) -> list[float]:
    _require(type(value) is list and len(value) == count, f"{path} must contain {count} samples")
    _require(all(_is_number(item) and item > 0.0 for item in value), f"{path} samples must be positive and finite")
    return [float(item) for item in value]


def _validate_micro_block(value: Any, path: str, full_threads: int) -> dict[str, Any]:
    block = _exact_keys(value, MICRO_KEYS, path)
    _require(block["kind"] == "micro", f"{path}.kind")
    _require(_positive_int(block["threads"]), f"{path}.threads")
    _require(block["threads"] <= full_threads, f"{path}.threads exceeds full_threads")
    _require(_is_int(block["repeats"]) and block["repeats"] >= 3, f"{path}.repeats")
    _require(_nonnegative_int(block["warmup"]), f"{path}.warmup")
    kernel = _validate_kernel(block["kernel"], f"{path}.kernel")
    _require(
        block["system_blas_error"] is None or _nonempty_string(block["system_blas_error"]),
        f"{path}.system_blas_error",
    )
    _require(type(block["rows"]) is list and block["rows"], f"{path}.rows must be non-empty")

    parsed: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, int, int], str]] = set()
    route_availability: dict[str, set[bool]] = {route: set() for route in ROUTES}
    for index, raw_row in enumerate(block["rows"]):
        row_path = f"{path}.rows[{index}]"
        _require(type(raw_row) is dict, f"{row_path} must be an object")
        _require(type(raw_row.get("available")) is bool, f"{row_path}.available must be boolean")
        shape = _validate_shape(raw_row.get("shape"), f"{row_path}.shape")
        route = raw_row.get("route")
        _require(route in ROUTES, f"{row_path}.route is unsupported")
        _require(raw_row.get("threads") == block["threads"], f"{row_path}.threads must match block")
        key = (shape, route)
        _require(key not in seen, f"{row_path} duplicates shape/route")
        seen.add(key)
        route_availability[route].add(raw_row["available"])

        if not raw_row["available"]:
            row = _exact_keys(raw_row, MICRO_UNAVAILABLE_KEYS, row_path)
            _require(_nonempty_string(row["error"]), f"{row_path}.error")
            _require(route in ("sme", "system_blas"), f"{row_path} mandatory route cannot be unavailable")
            parsed.append({"shape": shape, "route": route, "available": False})
            continue

        row = _exact_keys(raw_row, MICRO_AVAILABLE_KEYS, row_path)
        samples = _validate_samples(row["samples_s"], block["repeats"], f"{row_path}.samples_s")
        median = statistics.median(samples)
        _close(row["median_s"], median, f"{row_path}.median_s")
        _close(row["min_s"], min(samples), f"{row_path}.min_s")
        _close(row["max_s"], max(samples), f"{row_path}.max_s")
        _require(float(row["min_s"]) <= float(row["median_s"]) <= float(row["max_s"]), f"{row_path} ordering")
        m, k, n = shape
        expected_gflops = 2.0 * m * k * n / median / 1e9
        unique_bytes = 8 * (m * k + k * n + m * n)
        expected_traffic = unique_bytes / median / 1e9
        _close(row["gflops"], expected_gflops, f"{row_path}.gflops")
        _close(row["min_traffic_gb_s"], expected_traffic, f"{row_path}.min_traffic_gb_s")
        _require(
            _is_number(row["relative_max_error"]) and 0.0 <= row["relative_max_error"] <= MAX_RELATIVE_ERROR,
            f"{row_path}.relative_max_error",
        )
        parsed.append(
            {
                "shape": shape,
                "route": route,
                "available": True,
                "relative_max_error": float(row["relative_max_error"]),
                "median_s": median,
                "gflops": expected_gflops,
                "min_traffic_gb_s": expected_traffic,
            }
        )

    shapes = {shape for shape, _ in seen}
    _require(shapes in (set(FULL_SHAPES), set(SMOKE_SHAPES)), f"{path}.rows shape set is incomplete or unknown")
    _require(len(seen) == len(shapes) * len(ROUTES), f"{path}.rows must include every route for every shape")
    _require(route_availability["portable"] == {True}, f"{path} portable route must be available")
    _require(route_availability["torch_wheel"] == {True}, f"{path} torch_wheel route must be available")
    _require(len(route_availability["system_blas"]) == 1, f"{path} system_blas availability is mixed")
    if route_availability["system_blas"] == {False}:
        _require(_nonempty_string(block["system_blas_error"]), f"{path}.system_blas_error is required")
    else:
        _require(block["system_blas_error"] is None, f"{path}.system_blas_error conflicts with available rows")
    if not kernel["available"]:
        _require(route_availability["sme"] == {False}, f"{path} SME rows conflict with unavailable kernel")

    available = [row for row in parsed if row["available"]]
    return {
        "threads": block["threads"],
        "repeats": block["repeats"],
        "warmup": block["warmup"],
        "shape_count": len(shapes),
        "row_count": len(parsed),
        "available_rows": len(available),
        "unavailable_rows": len(parsed) - len(available),
        "max_relative_error": max((row["relative_max_error"] for row in available), default=0.0),
        "sme_available": kernel["available"],
    }


def _validate_worker(value: Any, path: str, block: dict[str, Any], expected_rank: int) -> dict[str, Any]:
    worker = _exact_keys(value, WORKER_KEYS, path)
    _require(worker["rank"] == expected_rank, f"{path}.rank")
    samples = _validate_samples(worker["samples_s"], block["steps"], f"{path}.samples_s")
    _close(worker["ms_per_step"], 1000.0 * statistics.mean(samples), f"{path}.ms_per_step")
    _close(worker["ms_min"], 1000.0 * min(samples), f"{path}.ms_min")
    _close(worker["ms_max"], 1000.0 * max(samples), f"{path}.ms_max")
    _require(worker["threads"] == block["threads_per_worker"], f"{path}.threads")
    _require(_positive_int(worker["cpus"]), f"{path}.cpus")
    _require(_positive_int(worker["nzl"]), f"{path}.nzl")
    _require(_nonnegative_int(worker["z0"]), f"{path}.z0")
    _require(_is_number(worker["setup_s"]) and worker["setup_s"] >= 0.0, f"{path}.setup_s")
    _require(worker["finite"] is True, f"{path}.finite must be true")
    _require(_nonnegative_int(worker["native_calls"]), f"{path}.native_calls")
    _require(_nonnegative_int(worker["fallback_calls"]), f"{path}.fallback_calls")
    return worker


def _validate_app_block(value: Any, path: str, top_memory: dict[str, Any], top_requested: Any) -> dict[str, Any]:
    block = _exact_keys(value, APP_KEYS, path)
    _require(block["kind"] == "app", f"{path}.kind")
    _require(block["tag"] in ("off", "on"), f"{path}.tag")
    _require(type(block["enabled"]) is bool, f"{path}.enabled")
    _require(block["enabled"] == (block["tag"] == "on"), f"{path}.tag/enabled mismatch")
    _require(_is_number(block["L"]) and block["L"] > 0.0, f"{path}.L")
    _require(_positive_int(block["P"]), f"{path}.P")
    grid = _validate_shape(block["grid"], f"{path}.grid")
    expected_ny = int(round(2.1 * float(block["L"])))
    expected_nx = int(round(6.0 * float(block["L"])))
    _require(grid == (expected_ny, expected_ny, expected_nx), f"{path}.grid is inconsistent with L")
    _require(block["cells"] == grid[0] * grid[1] * grid[2], f"{path}.cells")
    _require(block["P"] <= grid[0], f"{path}.P exceeds grid")
    _require(_is_int(block["steps"]) and block["steps"] >= 40, f"{path}.steps must be at least 40")
    _require(_nonnegative_int(block["warmup"]), f"{path}.warmup")
    _require(_positive_int(block["threads_per_worker"]), f"{path}.threads_per_worker")
    _require(block["dtype"] == "float64", f"{path}.dtype")
    _require(type(block["sme_available"]) is bool, f"{path}.sme_available")
    if block["enabled"]:
        _require(block["sme_available"], f"{path} enabled arm requires available SME")
    else:
        _require(not block["sme_available"], f"{path} disabled arm cannot report SME available")
    for key in ("ms_per_step_max", "ms_per_step_mean", "ms_min", "setup_s_max", "wall_s", "peak_rss_gb"):
        _require(_is_number(block[key]) and block[key] > 0.0, f"{path}.{key}")
    _require(block["finite"] is True, f"{path}.finite must be true")
    _require(_nonnegative_int(block["native_calls"]), f"{path}.native_calls")
    _require(_nonnegative_int(block["fallback_calls"]), f"{path}.fallback_calls")
    _require(_validate_memory(block["memory"], f"{path}.memory") == top_memory, f"{path}.memory differs from top level")
    _require(
        block["requested_cpus"] is None or _positive_int(block["requested_cpus"]),
        f"{path}.requested_cpus",
    )
    if block["requested_cpus"] is not None:
        _require(
            block["requested_cpus"] == block["P"] * block["threads_per_worker"],
            f"{path}.requested_cpus must equal P * threads_per_worker",
        )
        if top_requested is not None:
            _require(block["requested_cpus"] == top_requested, f"{path}.requested_cpus differs from top level")

    _require(type(block["workers"]) is list and len(block["workers"]) == block["P"], f"{path}.workers count")
    for index, raw in enumerate(block["workers"]):
        _require(type(raw) is dict, f"{path}.workers[{index}] must be an object")
        _require(_is_int(raw.get("rank")) and 0 <= raw["rank"] < block["P"], f"{path}.workers[{index}].rank")
    _require(len({raw["rank"] for raw in block["workers"]}) == block["P"], f"{path}.workers ranks must be unique")
    workers = [
        _validate_worker(raw, f"{path}.workers[{index}]", block, expected_rank=raw["rank"])
        for index, raw in enumerate(block["workers"])
    ]
    workers.sort(key=lambda worker: worker["rank"])
    _require([worker["rank"] for worker in workers] == list(range(block["P"])), f"{path}.workers rank set")
    _require(len({worker["cpus"] for worker in workers}) == 1, f"{path}.workers cpus are mixed")

    nz = grid[0]
    base, rem = divmod(nz, block["P"])
    for rank, worker in enumerate(workers):
        expected_nzl = base + (1 if rank < rem else 0)
        expected_z0 = rank * base + min(rank, rem)
        _require(worker["nzl"] == expected_nzl, f"{path}.workers[{rank}].nzl partition")
        _require(worker["z0"] == expected_z0, f"{path}.workers[{rank}].z0 partition")

    _close(block["ms_per_step_max"], max(worker["ms_per_step"] for worker in workers), f"{path}.ms_per_step_max")
    _close(
        block["ms_per_step_mean"],
        statistics.mean(worker["ms_per_step"] for worker in workers),
        f"{path}.ms_per_step_mean",
    )
    _close(block["ms_min"], min(worker["ms_min"] for worker in workers), f"{path}.ms_min")
    _close(block["setup_s_max"], max(worker["setup_s"] for worker in workers), f"{path}.setup_s_max")

    calls_per_worker = 2 * (block["steps"] + block["warmup"])
    total_calls = block["P"] * calls_per_worker
    for rank, worker in enumerate(workers):
        _require(
            worker["native_calls"] + worker["fallback_calls"] == calls_per_worker,
            f"{path}.workers[{rank}] call total",
        )
        _require(
            worker["native_calls"] in (0, calls_per_worker),
            f"{path}.workers[{rank}] mixed native/fallback calls",
        )
        if block["enabled"]:
            _require(worker["native_calls"] == calls_per_worker, f"{path}.workers[{rank}] enabled native calls")
        else:
            _require(worker["fallback_calls"] == calls_per_worker, f"{path}.workers[{rank}] disabled fallback calls")
    _require(block["native_calls"] == sum(worker["native_calls"] for worker in workers), f"{path}.native_calls sum")
    _require(block["fallback_calls"] == sum(worker["fallback_calls"] for worker in workers), f"{path}.fallback_calls sum")
    _require(block["native_calls"] + block["fallback_calls"] == total_calls, f"{path} call total")
    _require(
        float(block["wall_s"]) + REL_TOL >= max(sum(worker["samples_s"]) for worker in workers),
        f"{path}.wall_s is shorter than measured worker samples",
    )
    return block


def _validate_app_pair(blocks: list[dict[str, Any]], path: str) -> dict[str, Any]:
    if len(blocks) == 1:
        return {"arms": 1, "speedup_max": None, "speedup_mean": None}
    _require(len(blocks) == 2, f"{path} must contain one arm or an off/on pair")
    off, on = blocks
    _require(off["tag"] == "off" and on["tag"] == "on", f"{path} must contain off then on arms")
    for key in ("L", "P", "grid", "cells", "steps", "warmup", "threads_per_worker", "dtype", "memory", "requested_cpus"):
        _require(off[key] == on[key], f"{path} arms differ in {key}")
    return {
        "arms": 2,
        "speedup_max": float(off["ms_per_step_max"] / on["ms_per_step_max"]),
        "speedup_mean": float(off["ms_per_step_mean"] / on["ms_per_step_mean"]),
        "slowdown_max": float(on["ms_per_step_max"] / off["ms_per_step_max"]),
        "native_calls_on": on["native_calls"],
        "fallback_calls_on": on["fallback_calls"],
    }


def validate_report(report: Any, expected_mode: str | None = None) -> dict[str, Any]:
    """Validate a benchmark report and return independently recomputed metrics."""

    _require(type(report) is dict, "report must be an object")
    _require(TOP_REQUIRED <= set(report) <= TOP_ALLOWED, "report top-level fields are incomplete or unexpected")
    job_fields = set(report) & TOP_JOB_FIELDS
    _require(not job_fields or job_fields == TOP_JOB_FIELDS, "job metadata must be supplied as a complete set")
    if job_fields:
        _require(_nonempty_string(report["job_id"]), "job_id must be a non-empty string")
        _require(_positive_int(report["cpus"]), "cpus must be positive")
        _require(_is_number(report["waited_s"]) and report["waited_s"] >= 0.0, "waited_s")
        _require(_is_number(report["wall_s"]) and report["wall_s"] >= report["waited_s"], "wall_s")
        _require(report["rc"] == 0 and _is_int(report["rc"]), "rc must be integer zero")
        if report.get("requested_cpus") is not None:
            _require(report["requested_cpus"] == report["cpus"], "requested_cpus differs from cpus")

    memory = _validate_memory(report["memory"], "memory")
    _require(_positive_int(report["full_threads"]), "full_threads must be positive")
    _require(report["full_threads"] == memory["affinity_cpus"], "full_threads differs from memory.affinity_cpus")
    _require(report.get("requested_cpus") is None or _positive_int(report["requested_cpus"]), "requested_cpus")
    _require(_nonempty_string(report["torch_version"]), "torch_version")
    _require(_nonempty_string(report["platform"]), "platform")
    _require(type(report["micro"]) is list, "micro must be a list")
    _require(type(report["app"]) is list, "app must be a list")
    _require(bool(report["micro"]) or bool(report["app"]), "report has no benchmark blocks")
    if expected_mode == "micro":
        _require(bool(report["micro"]) and not report["app"], "expected micro-only report")
    elif expected_mode == "app":
        _require(bool(report["app"]) and not report["micro"], "expected app-only report")
    elif expected_mode == "all":
        _require(bool(report["micro"]) and bool(report["app"]), "expected micro and app blocks")
    else:
        _require(expected_mode is None, "expected_mode must be micro, app, all, or None")

    micro_blocks = [
        _validate_micro_block(block, f"micro[{index}]", report["full_threads"])
        for index, block in enumerate(report["micro"])
    ]
    _require(len({block["threads"] for block in micro_blocks}) == len(micro_blocks), "duplicate micro thread blocks")
    if micro_blocks:
        _require(len({block["repeats"] for block in micro_blocks}) == 1, "micro repeats differ between blocks")
        _require(len({block["warmup"] for block in micro_blocks}) == 1, "micro warmup differs between blocks")

    app_blocks = [
        _validate_app_block(block, f"app[{index}]", memory, report.get("requested_cpus"))
        for index, block in enumerate(report["app"])
    ]
    app_metrics = _validate_app_pair(app_blocks, "app") if app_blocks else {"arms": 0}
    return {
        "mode": "all" if micro_blocks and app_blocks else "micro" if micro_blocks else "app",
        "micro": {
            "blocks": len(micro_blocks),
            "rows": sum(block["row_count"] for block in micro_blocks),
            "available_rows": sum(block["available_rows"] for block in micro_blocks),
            "unavailable_rows": sum(block["unavailable_rows"] for block in micro_blocks),
            "max_relative_error": max((block["max_relative_error"] for block in micro_blocks), default=0.0),
            "threads": [block["threads"] for block in micro_blocks],
        },
        "app": app_metrics,
    }


class Mutation(NamedTuple):
    name: str
    apply: Callable[[dict[str, Any]], None]


def _micro_row(report: dict[str, Any], route: str | None = None, available: bool | None = None) -> dict[str, Any]:
    for row in report["micro"][0]["rows"]:
        if route is not None and row["route"] != route:
            continue
        if available is not None and row["available"] != available:
            continue
        return row
    raise RuntimeError("mutation target row not found")


def _app_block(report: dict[str, Any], tag: str = "on") -> dict[str, Any]:
    return next(block for block in report["app"] if block["tag"] == tag)


def _m_top_extra(report: dict[str, Any]) -> None:
    report["unexpected"] = 1


def _m_top_missing(report: dict[str, Any]) -> None:
    del report["platform"]


def _m_rc(report: dict[str, Any]) -> None:
    report["rc"] = 1


def _m_cpus_bool(report: dict[str, Any]) -> None:
    report["cpus"] = True


def _m_memory_batch(report: dict[str, Any]) -> None:
    report["memory"]["memory_batch"] = "fast" if report["memory"]["memory_batch"] == "slow" else "slow"


def _m_affinity(report: dict[str, Any]) -> None:
    report["memory"]["affinity_cpus"] = 0


def _m_full_threads(report: dict[str, Any]) -> None:
    report["full_threads"] += 1


def _m_requested_zero(report: dict[str, Any]) -> None:
    report["requested_cpus"] = 0


def _m_block_extra(report: dict[str, Any]) -> None:
    report["micro"][0]["unexpected"] = 1


def _m_repeats_bool(report: dict[str, Any]) -> None:
    report["micro"][0]["repeats"] = True


def _m_warmup_negative(report: dict[str, Any]) -> None:
    report["micro"][0]["warmup"] = -1


def _m_threads_zero(report: dict[str, Any]) -> None:
    report["micro"][0]["threads"] = 0


def _m_kernel_inconsistent(report: dict[str, Any]) -> None:
    report["micro"][0]["kernel"]["enabled"] = False


def _m_kernel_extra(report: dict[str, Any]) -> None:
    report["micro"][0]["kernel"]["unexpected"] = 1


def _m_blas_error(report: dict[str, Any]) -> None:
    report["micro"][0]["system_blas_error"] = "unexpected error"


def _m_rows_missing(report: dict[str, Any]) -> None:
    report["micro"][0]["rows"].pop()


def _m_row_duplicate(report: dict[str, Any]) -> None:
    report["micro"][0]["rows"].append(copy.deepcopy(report["micro"][0]["rows"][0]))


def _m_route_unknown(report: dict[str, Any]) -> None:
    _micro_row(report)["route"] = "unknown"


def _m_shape_unknown(report: dict[str, Any]) -> None:
    _micro_row(report)["shape"] = [1, 1, 1]


def _m_row_extra(report: dict[str, Any]) -> None:
    _micro_row(report)["unexpected"] = 1


def _m_row_threads(report: dict[str, Any]) -> None:
    _micro_row(report)["threads"] += 1


def _m_samples_short(report: dict[str, Any]) -> None:
    _micro_row(report)["samples_s"].pop()


def _m_samples_nan(report: dict[str, Any]) -> None:
    _micro_row(report)["samples_s"][0] = float("nan")


def _m_sample_zero(report: dict[str, Any]) -> None:
    _micro_row(report)["samples_s"][0] = 0.0


def _m_median(report: dict[str, Any]) -> None:
    _micro_row(report)["median_s"] *= 2.0


def _m_min(report: dict[str, Any]) -> None:
    _micro_row(report)["min_s"] *= 2.0


def _m_max(report: dict[str, Any]) -> None:
    _micro_row(report)["max_s"] *= 2.0


def _m_gflops(report: dict[str, Any]) -> None:
    _micro_row(report)["gflops"] *= 2.0


def _m_traffic(report: dict[str, Any]) -> None:
    _micro_row(report)["min_traffic_gb_s"] *= 2.0


def _m_relative_error(report: dict[str, Any]) -> None:
    _micro_row(report)["relative_max_error"] = 2e-12


def _m_unavailable_extra(report: dict[str, Any]) -> None:
    row = _micro_row(report, route="sme", available=True)
    row.clear()
    row.update({"shape": [19, 19, 4096], "route": "sme", "threads": report["micro"][0]["threads"], "available": False, "error": "shape unsupported", "median_s": 1.0})


def _m_blas_mixed(report: dict[str, Any]) -> None:
    row = _micro_row(report, route="system_blas", available=True)
    row.clear()
    row.update({"shape": [19, 19, 4096], "route": "system_blas", "threads": report["micro"][0]["threads"], "available": False, "error": "unexpected"})


def _a_extra(report: dict[str, Any]) -> None:
    _app_block(report)["unexpected"] = 1


def _a_cells(report: dict[str, Any]) -> None:
    _app_block(report)["cells"] += 1


def _a_grid(report: dict[str, Any]) -> None:
    block = _app_block(report)
    block["grid"][0] += 1
    block["cells"] = block["grid"][0] * block["grid"][1] * block["grid"][2]


def _a_worker_count(report: dict[str, Any]) -> None:
    _app_block(report)["workers"].pop()


def _a_rank_duplicate(report: dict[str, Any]) -> None:
    _app_block(report)["workers"][1]["rank"] = 0


def _a_partition_gap(report: dict[str, Any]) -> None:
    _app_block(report)["workers"][1]["z0"] += 1


def _a_samples_short(report: dict[str, Any]) -> None:
    _app_block(report)["workers"][0]["samples_s"].pop()


def _a_sample_nan(report: dict[str, Any]) -> None:
    _app_block(report)["workers"][0]["samples_s"][0] = float("nan")


def _a_ms_mean(report: dict[str, Any]) -> None:
    _app_block(report)["workers"][0]["ms_per_step"] += 1.0


def _a_ms_min(report: dict[str, Any]) -> None:
    _app_block(report)["workers"][0]["ms_min"] += 1.0


def _a_setup_max(report: dict[str, Any]) -> None:
    _app_block(report)["setup_s_max"] += 1.0


def _a_finite(report: dict[str, Any]) -> None:
    _app_block(report)["finite"] = False


def _a_peak_rss(report: dict[str, Any]) -> None:
    _app_block(report)["peak_rss_gb"] = 0.0


def _a_dtype(report: dict[str, Any]) -> None:
    _app_block(report)["dtype"] = "float32"


def _a_worker_threads(report: dict[str, Any]) -> None:
    _app_block(report)["workers"][0]["threads"] += 1


def _a_memory(report: dict[str, Any]) -> None:
    _app_block(report)["memory"]["memory_batch"] = "fast"


def _a_requested(report: dict[str, Any]) -> None:
    _app_block(report)["requested_cpus"] += 1


def _a_wall_short(report: dict[str, Any]) -> None:
    block = _app_block(report)
    block["wall_s"] = max(sum(worker["samples_s"]) for worker in block["workers"]) / 2.0


def _a_sme_unavailable(report: dict[str, Any]) -> None:
    _app_block(report)["sme_available"] = False


def _a_call_sum(report: dict[str, Any]) -> None:
    _app_block(report)["native_calls"] += 1


def _a_worker_mixed(report: dict[str, Any]) -> None:
    block = _app_block(report)
    worker = block["workers"][0]
    worker["native_calls"] -= 1
    worker["fallback_calls"] += 1
    block["native_calls"] -= 1
    block["fallback_calls"] += 1


def _a_pair_warmup(report: dict[str, Any]) -> None:
    _app_block(report)["warmup"] += 1


def _a_pair_tag(report: dict[str, Any]) -> None:
    _app_block(report)["tag"] = "off"


def _a_steps_bool(report: dict[str, Any]) -> None:
    _app_block(report)["steps"] = True


def _a_worker_extra(report: dict[str, Any]) -> None:
    _app_block(report)["workers"][0]["unexpected"] = 1


MICRO_MUTATIONS = (
    Mutation("top_extra_field", _m_top_extra),
    Mutation("top_missing_platform", _m_top_missing),
    Mutation("nonzero_rc", _m_rc),
    Mutation("boolean_cpus", _m_cpus_bool),
    Mutation("memory_batch_mismatch", _m_memory_batch),
    Mutation("zero_affinity", _m_affinity),
    Mutation("full_threads_mismatch", _m_full_threads),
    Mutation("zero_requested_cpus", _m_requested_zero),
    Mutation("micro_block_extra_field", _m_block_extra),
    Mutation("boolean_repeats", _m_repeats_bool),
    Mutation("negative_warmup", _m_warmup_negative),
    Mutation("zero_threads", _m_threads_zero),
    Mutation("kernel_enabled_mismatch", _m_kernel_inconsistent),
    Mutation("kernel_extra_field", _m_kernel_extra),
    Mutation("system_blas_error_mismatch", _m_blas_error),
    Mutation("missing_row", _m_rows_missing),
    Mutation("duplicate_row", _m_row_duplicate),
    Mutation("unknown_route", _m_route_unknown),
    Mutation("unknown_shape_set", _m_shape_unknown),
    Mutation("row_extra_field", _m_row_extra),
    Mutation("row_threads_mismatch", _m_row_threads),
    Mutation("short_samples", _m_samples_short),
    Mutation("nan_sample", _m_samples_nan),
    Mutation("zero_sample", _m_sample_zero),
    Mutation("median_mismatch", _m_median),
    Mutation("min_mismatch", _m_min),
    Mutation("max_mismatch", _m_max),
    Mutation("gflops_mismatch", _m_gflops),
    Mutation("traffic_mismatch", _m_traffic),
    Mutation("relative_error_over_limit", _m_relative_error),
    Mutation("unavailable_row_extra_metric", _m_unavailable_extra),
    Mutation("mixed_system_blas_availability", _m_blas_mixed),
)

APP_MUTATIONS = (
    Mutation("app_extra_field", _a_extra),
    Mutation("cells_mismatch", _a_cells),
    Mutation("grid_l_mismatch", _a_grid),
    Mutation("worker_count_mismatch", _a_worker_count),
    Mutation("duplicate_rank", _a_rank_duplicate),
    Mutation("partition_gap", _a_partition_gap),
    Mutation("short_worker_samples", _a_samples_short),
    Mutation("nan_worker_sample", _a_sample_nan),
    Mutation("worker_mean_mismatch", _a_ms_mean),
    Mutation("worker_min_mismatch", _a_ms_min),
    Mutation("setup_max_mismatch", _a_setup_max),
    Mutation("false_finite", _a_finite),
    Mutation("zero_peak_rss", _a_peak_rss),
    Mutation("wrong_dtype", _a_dtype),
    Mutation("worker_threads_mismatch", _a_worker_threads),
    Mutation("memory_mismatch", _a_memory),
    Mutation("requested_cpus_mismatch", _a_requested),
    Mutation("wall_shorter_than_samples", _a_wall_short),
    Mutation("enabled_sme_unavailable", _a_sme_unavailable),
    Mutation("native_call_sum_mismatch", _a_call_sum),
    Mutation("mixed_worker_calls", _a_worker_mixed),
    Mutation("pair_warmup_mismatch", _a_pair_warmup),
    Mutation("pair_tag_mismatch", _a_pair_tag),
    Mutation("boolean_steps", _a_steps_bool),
    Mutation("worker_extra_field", _a_worker_extra),
)


def _run_mutations(report: dict[str, Any], mutations: tuple[Mutation, ...]) -> dict[str, Any]:
    rows = []
    for mutation in mutations:
        broken = copy.deepcopy(report)
        try:
            mutation.apply(broken)
        except Exception as exc:  # mutation harness failure is not a validator rejection
            rows.append({"name": mutation.name, "rejected": False, "harness_error": type(exc).__name__})
            continue
        try:
            validate_report(broken)
        except ValueError as exc:
            rows.append({"name": mutation.name, "rejected": True, "reason": str(exc)})
        except Exception as exc:  # a crash is not fail-closed validation
            rows.append({"name": mutation.name, "rejected": False, "crash": type(exc).__name__})
        else:
            rows.append({"name": mutation.name, "rejected": False, "false_accept": True})
    rejected = sum(row["rejected"] for row in rows)
    return {
        "total": len(rows),
        "rejected": rejected,
        "false_accepts": [row["name"] for row in rows if row.get("false_accept")],
        "crashes": [row["name"] for row in rows if row.get("crash")],
        "harness_errors": [row["name"] for row in rows if row.get("harness_error")],
        "rows": rows,
    }


def _fresh_smoke_metrics() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import benchmarks.sme_f64_gemm_benchmark as bench

    report = {
        "memory": bench._memory_record(),
        "requested_cpus": None,
        "full_threads": len(bench.os.sched_getaffinity(0)),
        "torch_version": str(bench.torch.__version__),
        "platform": bench.platform.machine(),
        "micro": [bench.run_micro(threads=1, repeats=3, warmup=1, smoke=True)],
        "app": [],
    }
    return validate_report(report, expected_mode="micro")


def _markdown(evidence: dict[str, Any]) -> str:
    lines = [
        "# SME FP64 benchmark evidence audit",
        "",
        "## Contract and method",
        "",
        "The audit treats raw `samples_s` and worker records as the source of truth. "
        "It independently recomputes medians, extrema, GFLOPS, minimum memory traffic, "
        "worker means, slab partitions, call accounting, and off/on speedup. "
        "A report passes only when every derived field agrees and every predeclared "
        "mutation is rejected without a crash.",
        "",
        "## Results",
        "",
        "| source | status | micro rows | app arms | mutations rejected | key result |",
        "|---|---|---:|---:|---:|---|",
    ]
    app_speedup = None
    max_relative_error = 0.0
    source_hashes = []
    for source in evidence["sources"]:
        metrics = source["metrics"]
        mutation = source["mutations"]
        max_relative_error = max(max_relative_error, metrics["micro"]["max_relative_error"])
        if metrics["mode"] == "micro":
            key = f"max relative error {metrics['micro']['max_relative_error']:.3e}"
        else:
            speedup = metrics["app"].get("speedup_max")
            app_speedup = speedup
            key = "single arm" if speedup is None else f"off/on speedup {speedup:.6f}x"
        lines.append(
            f"| {source['path']} | {source['status']} | {metrics['micro']['rows']} | "
            f"{metrics['app']['arms']} | {mutation['rejected']}/{mutation['total']} | {key} |"
        )
        source_hashes.append(f"- `{source['path']}`: `{source['sha256']}`")

    if source_hashes:
        lines.extend(["", "Source identities:", "", *source_hashes, ""])

    fresh = evidence.get("fresh_smoke")
    if fresh:
        max_relative_error = max(max_relative_error, fresh["micro"]["max_relative_error"])
        lines.extend(
            [
                "## Fresh portable smoke",
                "",
                f"Rows: {fresh['micro']['rows']}; available: {fresh['micro']['available_rows']}; "
                f"unavailable: {fresh['micro']['unavailable_rows']}; "
                f"max relative error: {fresh['micro']['max_relative_error']:.3e}.",
                "",
            ]
        )

    summary = evidence["summary"]
    lines.extend(
        [
            "## Mutation and error judgment",
            "",
            f"- Mutations rejected: {summary['rejected']}/{summary['total']}.",
            f"- False accepts: {summary['false_accepts']}; crashes: {summary['crashes']}; "
            f"harness errors: {summary['harness_errors']}.",
            f"- Maximum GEMM relative error: {max_relative_error:.3e}; "
            f"limit: {MAX_RELATIVE_ERROR:.1e}; `<3%`: yes.",
        ]
    )
    if app_speedup is not None:
        lines.append(
            f"- Historical application off/on speedup: {app_speedup:.6f}x; "
            f"required: at least 1.5x; target met: {'yes' if app_speedup >= 1.5 else 'no'}."
        )
    lines.extend(
        [
            "- Physical force/drag accuracy: not applicable; this benchmark measures a periodic fast-step, not production drag.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.py \\",
            "  --input docs/evidence/gemm_sme/microbenchmark.json \\",
            "  --input docs/evidence/gemm_sme/application.json --fresh-smoke \\",
            "  --out docs/evidence/theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.json \\",
            "  --md-out docs/theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.md",
            "PYTHONPATH=src python3 -m pytest \\",
            "  tests/test_theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.py -q",
            "```",
            "",
            "## Limitations and disposition",
            "",
            "The audit validates archived evidence and a portable container micro smoke. "
            "It does not reproduce remote SME hardware performance and does not establish "
            "physical SUBOFF accuracy. The historical application arm remains a performance "
            "failure against its declared target even though its evidence is internally consistent. "
            "Disposition: the validator is suitable for fail-closed benchmark evidence checks; "
            "independent review is still required.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", action="append", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path)
    parser.add_argument("--fresh-smoke", action="store_true")
    parser.add_argument("--no-mutations", action="store_true")
    args = parser.parse_args(argv)
    if not args.input and not args.fresh_smoke:
        parser.error("at least one --input or --fresh-smoke is required")

    sources = []
    for path in args.input:
        raw = path.read_bytes()
        report = json.loads(raw)
        metrics = validate_report(report)
        mutations = {"total": 0, "rejected": 0, "false_accepts": [], "crashes": [], "harness_errors": [], "rows": []}
        if not args.no_mutations:
            selected = MICRO_MUTATIONS if report.get("micro") else APP_MUTATIONS
            mutations = _run_mutations(report, selected)
        sources.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "status": "PASS",
                "metrics": metrics,
                "mutations": mutations,
            }
        )

    fresh = _fresh_smoke_metrics() if args.fresh_smoke else None
    total = sum(source["mutations"]["total"] for source in sources)
    rejected = sum(source["mutations"]["rejected"] for source in sources)
    false_accepts = sum(len(source["mutations"]["false_accepts"]) for source in sources)
    crashes = sum(len(source["mutations"]["crashes"]) for source in sources)
    harness_errors = sum(len(source["mutations"]["harness_errors"]) for source in sources)
    passed = false_accepts == 0 and crashes == 0 and harness_errors == 0 and rejected == total
    evidence = {
        "schema": SCHEMA_VERSION,
        "sources": sources,
        "fresh_smoke": fresh,
        "summary": {
            "status": "PASS" if passed else "FAIL",
            "sources": len(sources),
            "total": total,
            "rejected": rejected,
            "false_accepts": false_accepts,
            "crashes": crashes,
            "harness_errors": harness_errors,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    md_out = args.md_out or args.out.with_suffix(".md")
    md_out.write_text(_markdown(evidence), encoding="utf-8")
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
