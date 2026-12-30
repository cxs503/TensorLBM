#!/usr/bin/env python3
"""Strict provenance gate for the schema-v1 L=120 sharded-AD scale ledger.

The legacy verifier recomputes derived fields, but it trusts the caller's source
list, configuration, calibration payload, and optional hash entries.  This gate
pins the schema-v1 contract, recomputes every derived section from the fixed
source set, validates calibration arithmetic and flags, and rejects unknown
keys.  It does not modify the ledger or its source data.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any, Callable

TASK_KEY = "theme-adapp-1230-1945-13"
LEDGER_TOOL = Path("tools/theme_adapp_1229_1759_53_scale_ledger.py")
LEDGER_RESULTS = Path(
    "docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json"
)
EXPECTED_SCHEMA = "tensorlbm.adapp-l120-scale-ledger/v1"
EXPECTED_LEDGER_TASK_KEY = "theme_adapp_1229_1759_53"
EXPECTED_RECORD_COUNT = 20
EXPECTED_GROUP_COUNT = 15
GRADIENT_LIMIT = 1.0e-3
EXPECTED_CALIBRATION_STABLE_SHA256 = "eb5d699f51dbaf0dac36141c92b3161d5a74f17952366a168af059800118658d"
HASH_RE = re.compile(r"^[0-9a-f]{64}$")

EXPECTED_CONFIG: dict[str, Any] = {
    "l120_sources": [
        "docs/evidence/ad_shard1/runs_p1p.json",
        "docs/evidence/ad_shard1/runs_p1q.json",
        "docs/evidence/ad_shard1/runs_p1r.json",
        "docs/evidence/ad_shard1/runs_p1s.json",
        "docs/evidence/ad_shard1/runs_p1t.json",
        "docs/evidence/ad_shard1/runs_p1u.json",
    ],
    "bf16_reference_tool": "tools/theme_adapp_1229_1559_63_bf16_vjp.py",
    "benchmark": {
        "shapes": [[6, 6, 6], [8, 8, 8]],
        "steps": [20, 40],
        "repeats": 3,
        "threads": 1,
        "dtype": "float64",
        "tau": 0.9,
        "seed": 7123,
        "probe_seed": 90421,
        "gradient_relative_l2_limit": GRADIENT_LIMIT,
    },
    "memory_caps_gib_per_rank": [6.0, 8.0, 12.0],
    "extrapolation_windows": [20, 200, 2000],
}
EXPECTED_TOP_LEVEL_KEYS = {
    "schema",
    "task_key",
    "config",
    "source_sha256",
    "l120_record_count",
    "l120_records",
    "l120_groups",
    "bf16_calibration",
    "calibration_summary",
    "extrapolation",
    "recommendation",
    "verdict",
}
CASE_KEYS = {
    "shape",
    "steps",
    "exact",
    "split_bf16",
    "forward_bitwise_equal",
    "loss_bitwise_equal",
    "gradient_relative_l2",
    "forward_time_ratio",
    "backward_time_ratio",
    "total_time_ratio",
    "saved_bytes_equal",
}
BACKEND_KEYS = {
    "forward_s_median",
    "backward_s_median",
    "total_s_median",
    "saved_bytes",
    "saved_bytes_per_cell_step",
    "gradient_finite",
    "field_finite",
    "loss",
}
TIMING_KEYS = ("forward_s_median", "backward_s_median", "total_s_median")


def _load_ledger_tool(repo_root: Path) -> Any:
    path = repo_root / LEDGER_TOOL
    spec = importlib.util.spec_from_file_location("strict_gate_legacy_scale_ledger", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load ledger tool from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_keys(
    actual: dict[str, Any], expected_keys: set[str], path: str, errors: list[str]
) -> None:
    actual_keys = set(actual)
    for key in sorted(expected_keys - actual_keys):
        errors.append(f"{path}.{key}: missing")
    for key in sorted(actual_keys - expected_keys):
        errors.append(f"{path}.{key}: unexpected key")


def _compare(actual: Any, expected: Any, path: str, errors: list[str]) -> None:
    """Compare with exact key/type contracts and tight floating tolerance."""

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            errors.append(f"{path}: expected object")
            return
        expected_keys = set(expected)
        actual_keys = set(actual)
        for key in sorted(expected_keys - actual_keys):
            errors.append(f"{path}.{key}: missing")
        for key in sorted(actual_keys - expected_keys):
            errors.append(f"{path}.{key}: unexpected key")
        for key in sorted(expected_keys & actual_keys):
            _compare(actual[key], expected[key], f"{path}.{key}", errors)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            errors.append(f"{path}: list length mismatch")
            return
        for index, value in enumerate(expected):
            _compare(actual[index], value, f"{path}[{index}]", errors)
        return
    if isinstance(expected, bool):
        if type(actual) is not bool or actual != expected:
            errors.append(f"{path}: {actual!r} != {expected!r}")
        return
    if isinstance(expected, int):
        if type(actual) is not int or actual != expected:
            errors.append(f"{path}: {actual!r} != {expected!r}")
        return
    if isinstance(expected, float):
        if type(actual) is not float or not math.isfinite(actual) or not math.isclose(
            actual, expected, rel_tol=1.0e-12, abs_tol=1.0e-15
        ):
            errors.append(f"{path}: {actual!r} != {expected!r}")
        return
    if type(actual) is not type(expected) or actual != expected:
        errors.append(f"{path}: {actual!r} != {expected!r}")


def _safe_source_path(repo_root: Path, source: Any) -> Path | None:
    if not isinstance(source, str) or not source or "\\" in source:
        return None
    raw_parts = source.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        return None
    pure = PurePosixPath(source)
    if pure.is_absolute():
        return None
    root = repo_root.resolve()
    candidate = root / pure
    if candidate.is_symlink():
        return None
    path = candidate.resolve()
    try:
        path.relative_to(root)
    except ValueError:
        return None
    if not path.is_file():
        return None
    return path


def _expected_source_hashes(repo_root: Path) -> dict[str, str]:
    sources = list(EXPECTED_CONFIG["l120_sources"]) + [
        EXPECTED_CONFIG["bf16_reference_tool"]
    ]
    hashes: dict[str, str] = {}
    for source in sources:
        path = _safe_source_path(repo_root, source)
        if path is None:
            raise ValueError(f"unsafe or missing source: {source}")
        hashes[source] = _sha256(path)
    return hashes


def _validate_group_contract(
    records: list[dict[str, Any]], groups: list[dict[str, Any]], errors: list[str]
) -> None:
    if len({record["source_pointer"] for record in records}) != len(records):
        errors.append("l120_records: duplicate source_pointer")
    buckets: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        buckets.setdefault(record["source"], []).append(record)
    if set(buckets) != set(EXPECTED_CONFIG["l120_sources"]):
        errors.append("l120_records: source coverage mismatch")

    by_key: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        key = (
            f"{record['form']}|W{record['steps']}|r{record['world_size']}"
            f"|t{record['threads']}|sdf{record['sdf_dtype']}"
        )
        by_key.setdefault(key, []).append(record)
    if set(by_key) != {group["key"] for group in groups}:
        errors.append("l120_groups: key coverage mismatch")

    metadata: dict[str, dict[str, Any]] = {}
    for key, rows in by_key.items():
        for field in ("dtype", "checkpoint", "grid", "total_cells", "cells_per_rank"):
            values = {json.dumps(row[field], sort_keys=True) for row in rows}
            if len(values) != 1:
                errors.append(f"l120_groups.{key}: heterogeneous {field}")
        metadata[key] = rows[0]

    for group in groups:
        key = group["key"]
        row = metadata[key]
        if group["world_size"] < 4:
            expected_speedup = None
            expected_efficiency = None
        else:
            controls = [
                candidate
                for candidate in groups
                if candidate["world_size"] == 4
                and candidate["form"] == row["form"]
                and candidate["steps"] == row["steps"]
                and candidate["threads"] == row["threads"]
                and candidate["sdf_dtype"] == row["sdf_dtype"]
                and candidate["checkpoint"] == row["checkpoint"]
                and candidate["grid"] == row["grid"]
                and candidate["total_cells"] == row["total_cells"]
                and metadata[candidate["key"]]["dtype"] == row["dtype"]
            ]
            if len(controls) > 1:
                errors.append(f"l120_groups.{key}: ambiguous four-rank control")
                expected_speedup = None
                expected_efficiency = None
            elif not controls:
                expected_speedup = None
                expected_efficiency = None
            else:
                control = controls[0]
                expected_speedup = (
                    control["ad_step_s_median"] / group["ad_step_s_median"]
                )
                expected_efficiency = expected_speedup / (group["world_size"] / 4.0)
        _compare(
            group.get("speedup_vs_world4"),
            expected_speedup,
            f"l120_groups.{key}.speedup_vs_world4",
            errors,
        )
        _compare(
            group.get("scaling_efficiency_vs_world4"),
            expected_efficiency,
            f"l120_groups.{key}.scaling_efficiency_vs_world4",
            errors,
        )


def _validate_calibration(calibration: Any, errors: list[str]) -> None:
    if not isinstance(calibration, list):
        errors.append("bf16_calibration: expected list")
        return
    expected_cases = [
        (shape, steps)
        for shape in EXPECTED_CONFIG["benchmark"]["shapes"]
        for steps in EXPECTED_CONFIG["benchmark"]["steps"]
    ]
    if len(calibration) != len(expected_cases):
        errors.append("bf16_calibration: expected exactly four ordered cases")
    for index, case in enumerate(calibration):
        path = f"bf16_calibration[{index}]"
        if not isinstance(case, dict):
            errors.append(f"{path}: expected object")
            continue
        _require_keys(case, CASE_KEYS, path, errors)
        if index < len(expected_cases):
            shape, steps = expected_cases[index]
            _compare(case.get("shape"), shape, f"{path}.shape", errors)
            _compare(case.get("steps"), steps, f"{path}.steps", errors)
        for backend_name in ("exact", "split_bf16"):
            backend = case.get(backend_name)
            backend_path = f"{path}.{backend_name}"
            if not isinstance(backend, dict):
                errors.append(f"{backend_path}: expected object")
                continue
            _require_keys(backend, BACKEND_KEYS, backend_path, errors)
            for key in TIMING_KEYS:
                value = backend.get(key)
                if not _is_finite_number(value) or float(value) <= 0.0:
                    errors.append(f"{backend_path}.{key}: expected finite positive number")
            total = backend.get("total_s_median")
            forward = backend.get("forward_s_median")
            backward = backend.get("backward_s_median")
            if all(_is_finite_number(value) for value in (total, forward, backward)):
                if float(total) + 1.0e-15 < max(float(forward), float(backward)):
                    errors.append(f"{backend_path}.total_s_median: below phase time")
            saved_bytes = backend.get("saved_bytes")
            if type(saved_bytes) is not int or saved_bytes <= 0:
                errors.append(f"{backend_path}.saved_bytes: expected positive integer")
                expected_per_cell = None
            else:
                shape = case.get("shape")
                steps = case.get("steps")
                if (
                    isinstance(shape, list)
                    and len(shape) == 3
                    and all(type(value) is int and value > 0 for value in shape)
                    and type(steps) is int
                    and steps > 0
                ):
                    expected_per_cell = saved_bytes / (math.prod(shape) * steps)
                else:
                    expected_per_cell = None
            per_cell = backend.get("saved_bytes_per_cell_step")
            if expected_per_cell is None:
                if not _is_finite_number(per_cell) or float(per_cell) <= 0.0:
                    errors.append(
                        f"{backend_path}.saved_bytes_per_cell_step: expected positive number"
                    )
            else:
                _compare(
                    per_cell,
                    float(expected_per_cell),
                    f"{backend_path}.saved_bytes_per_cell_step",
                    errors,
                )
            for key in ("gradient_finite", "field_finite"):
                if case.get(backend_name, {}).get(key) is not True:
                    errors.append(f"{backend_path}.{key}: expected true")
            if not _is_finite_number(backend.get("loss")):
                errors.append(f"{backend_path}.loss: expected finite number")

        for key in (
            "forward_bitwise_equal",
            "loss_bitwise_equal",
            "saved_bytes_equal",
        ):
            if case.get(key) is not True:
                errors.append(f"{path}.{key}: expected true")
        exact = case.get("exact")
        split = case.get("split_bf16")
        if isinstance(exact, dict) and isinstance(split, dict):
            if exact.get("loss") != split.get("loss"):
                errors.append(f"{path}: loss values differ while equality flag is true")
            if exact.get("saved_bytes") != split.get("saved_bytes"):
                errors.append(f"{path}: saved bytes differ while equality flag is true")
            ratios = {
                "forward_time_ratio": ("forward_s_median",),
                "backward_time_ratio": ("backward_s_median",),
                "total_time_ratio": ("total_s_median",),
            }
            for ratio_key, (timing_key,) in ratios.items():
                numerator = split.get(timing_key)
                denominator = exact.get(timing_key)
                if _is_finite_number(numerator) and _is_finite_number(denominator):
                    if float(denominator) <= 0.0:
                        errors.append(f"{path}.{ratio_key}: non-positive denominator")
                    else:
                        _compare(
                            case.get(ratio_key),
                            float(numerator) / float(denominator),
                            f"{path}.{ratio_key}",
                            errors,
                        )
                else:
                    errors.append(f"{path}.{ratio_key}: non-finite operands")
        gradient_error = case.get("gradient_relative_l2")
        if (
            not _is_finite_number(gradient_error)
            or float(gradient_error) < 0.0
            or float(gradient_error) > GRADIENT_LIMIT
        ):
            errors.append(f"{path}.gradient_relative_l2: outside [0, {GRADIENT_LIMIT}]")


def _calibration_stable_projection(calibration: Any) -> list[dict[str, Any]]:
    if not isinstance(calibration, list):
        raise TypeError("calibration is not a list")
    backend_keys = (
        "saved_bytes",
        "saved_bytes_per_cell_step",
        "gradient_finite",
        "field_finite",
        "loss",
    )
    projection: list[dict[str, Any]] = []
    for case in calibration:
        if not isinstance(case, dict):
            raise TypeError("calibration case is not an object")
        row = {
            "shape": case["shape"],
            "steps": case["steps"],
            "forward_bitwise_equal": case["forward_bitwise_equal"],
            "loss_bitwise_equal": case["loss_bitwise_equal"],
            "saved_bytes_equal": case["saved_bytes_equal"],
            "gradient_relative_l2": case["gradient_relative_l2"],
        }
        for backend_name in ("exact", "split_bf16"):
            backend = case[backend_name]
            row[backend_name] = {key: backend[key] for key in backend_keys}
        projection.append(row)
    return projection


def _validate_summary(summary: Any, errors: list[str]) -> None:
    if not isinstance(summary, dict):
        errors.append("calibration_summary: expected object")
        return
    for key in (
        "all_forward_bitwise_equal",
        "all_loss_bitwise_equal",
        "all_gradient_within_limit",
        "all_saved_bytes_equal",
    ):
        if summary.get(key) is not True:
            errors.append(f"calibration_summary.{key}: expected true")
    if summary.get("cases") != 4:
        errors.append("calibration_summary.cases: expected 4")
    model = summary.get("saved_bytes_model")
    if not isinstance(model, dict):
        errors.append("calibration_summary.saved_bytes_model: expected object")
    else:
        slope = model.get("bytes_per_cell_per_step")
        r2 = model.get("r2")
        if not _is_finite_number(slope) or float(slope) <= 0.0:
            errors.append("calibration_summary.saved_bytes_model: non-positive slope")
        if not _is_finite_number(r2) or not 0.99 < float(r2) <= 1.0:
            errors.append("calibration_summary.saved_bytes_model: r2 outside (0.99, 1]")


def verify_ledger(result: Any, repo_root: Path, tool: Any | None = None) -> list[str]:
    """Return all contract violations; an empty list means the artifact is admissible."""

    errors: list[str] = []
    if not isinstance(result, dict):
        return ["result: expected object"]
    if tool is None:
        tool = _load_ledger_tool(repo_root)
    _require_keys(result, EXPECTED_TOP_LEVEL_KEYS, "result", errors)
    if result.get("schema") != EXPECTED_SCHEMA:
        errors.append("schema: mismatch")
    if result.get("task_key") != EXPECTED_LEDGER_TASK_KEY:
        errors.append("task_key: mismatch")
    _compare(result.get("config"), EXPECTED_CONFIG, "config", errors)

    expected_hashes = _expected_source_hashes(repo_root)
    source_hashes = result.get("source_sha256")
    if not isinstance(source_hashes, dict):
        errors.append("source_sha256: expected object")
    else:
        _compare(source_hashes, expected_hashes, "source_sha256", errors)
        for source, value in source_hashes.items():
            if _safe_source_path(repo_root, source) is None:
                errors.append(f"source_sha256.{source}: unsafe source path")
            if not isinstance(value, str) or HASH_RE.fullmatch(value) is None:
                errors.append(f"source_sha256.{source}: invalid sha256 format")

    try:
        records = tool.extract_l120_records(
            repo_root, tuple(EXPECTED_CONFIG["l120_sources"])
        )
    except Exception as exc:  # fail closed on malformed source data
        errors.append(f"l120_records: recompute failed ({type(exc).__name__})")
        records = []
    _compare(result.get("l120_records"), records, "l120_records", errors)
    if result.get("l120_record_count") != EXPECTED_RECORD_COUNT:
        errors.append(f"l120_record_count: expected {EXPECTED_RECORD_COUNT}")
    if len(records) != EXPECTED_RECORD_COUNT:
        errors.append(f"l120_records: expected {EXPECTED_RECORD_COUNT} source records")

    try:
        groups = tool.group_records(records)
    except Exception as exc:
        errors.append(f"l120_groups: recompute failed ({type(exc).__name__})")
        groups = []
    _compare(result.get("l120_groups"), groups, "l120_groups", errors)
    if len(groups) != EXPECTED_GROUP_COUNT:
        errors.append(f"l120_groups: expected {EXPECTED_GROUP_COUNT} groups")
    if records and groups:
        _validate_group_contract(records, groups, errors)

    calibration = result.get("bf16_calibration")
    _validate_calibration(calibration, errors)
    try:
        stable_hash = _canonical_sha256(_calibration_stable_projection(calibration))
        if stable_hash != EXPECTED_CALIBRATION_STABLE_SHA256:
            errors.append("bf16_calibration: stable-field fingerprint mismatch")
    except Exception as exc:
        errors.append(f"bf16_calibration: stable fingerprint failed ({type(exc).__name__})")
    summary: dict[str, Any] | None = None
    if isinstance(calibration, list):
        try:
            summary = tool.calibration_summary(
                {
                    "cases": calibration,
                    "repeats": EXPECTED_CONFIG["benchmark"]["repeats"],
                    "threads": EXPECTED_CONFIG["benchmark"]["threads"],
                }
            )
        except Exception as exc:
            errors.append(
                f"calibration_summary: recompute failed ({type(exc).__name__})"
            )
    if summary is not None:
        _compare(result.get("calibration_summary"), summary, "calibration_summary", errors)
        _validate_summary(summary, errors)
        try:
            extrapolation = tool.build_extrapolation(
                groups,
                summary,
                tuple(EXPECTED_CONFIG["extrapolation_windows"]),
            )
            _compare(result.get("extrapolation"), extrapolation, "extrapolation", errors)
            recommendation = tool.build_recommendation(
                groups,
                summary,
                tuple(EXPECTED_CONFIG["memory_caps_gib_per_rank"]),
            )
            _compare(
                result.get("recommendation"),
                recommendation,
                "recommendation",
                errors,
            )
            verdict = tool.build_verdict(records, {"cases": calibration}, summary)
            _compare(result.get("verdict"), verdict, "verdict", errors)
            if verdict.get("pass") is not True:
                errors.append("verdict.pass: expected true")
        except Exception as exc:
            errors.append(f"derived sections: recompute failed ({type(exc).__name__})")
    return errors


def replay_calibration(result: dict[str, Any], repo_root: Path, tool: Any | None = None) -> dict[str, Any]:
    """Re-run the tiny calibration and compare deterministic, non-timing fields."""

    if tool is None:
        tool = _load_ledger_tool(repo_root)
    errors: list[str] = []
    try:
        replayed = tool.run_bf16_calibration(
            repo_root, repeats=EXPECTED_CONFIG["benchmark"]["repeats"]
        )["cases"]
    except Exception as exc:
        return {"pass": False, "cases": 0, "errors": [f"replay failed ({type(exc).__name__})"]}
    _validate_calibration(replayed, errors)
    archived = result.get("bf16_calibration")
    if not isinstance(archived, list) or len(archived) != len(replayed):
        errors.append("archived calibration: case count mismatch")
        return {"pass": False, "cases": len(replayed), "errors": errors}
    stable_backend_keys = (
        "saved_bytes",
        "saved_bytes_per_cell_step",
        "gradient_finite",
        "field_finite",
        "loss",
    )
    for index, (actual, expected) in enumerate(zip(archived, replayed)):
        path = f"bf16_calibration[{index}]"
        for key in ("shape", "steps", "forward_bitwise_equal", "loss_bitwise_equal", "saved_bytes_equal", "gradient_relative_l2"):
            _compare(actual.get(key), expected[key], f"{path}.{key}", errors)
        for backend_name in ("exact", "split_bf16"):
            for key in stable_backend_keys:
                _compare(
                    actual.get(backend_name, {}).get(key),
                    expected[backend_name][key],
                    f"{path}.{backend_name}.{key}",
                    errors,
                )
    return {
        "pass": not errors,
        "cases": len(replayed),
        "max_gradient_relative_l2": max(
            case["gradient_relative_l2"] for case in replayed
        ),
        "errors": errors,
        "timing_fields_compared": False,
    }


def _refresh_derived(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    """Recompute legacy-derived sections after a mutation, without strict checks."""

    config = result["config"]
    records = tool.extract_l120_records(repo_root, tuple(config["l120_sources"]))
    groups = tool.group_records(records)
    calibration = {
        "cases": result["bf16_calibration"],
        "repeats": config["benchmark"]["repeats"],
        "threads": 1,
    }
    summary = tool.calibration_summary(calibration)
    result["l120_records"] = records
    result["l120_record_count"] = len(records)
    result["l120_groups"] = groups
    result["calibration_summary"] = summary
    result["extrapolation"] = tool.build_extrapolation(
        groups, summary, tuple(config["extrapolation_windows"])
    )
    result["recommendation"] = tool.build_recommendation(
        groups, summary, tuple(config["memory_caps_gib_per_rank"])
    )
    result["verdict"] = tool.build_verdict(records, calibration, summary)


def _mutation_omit_bf16_hash(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["source_sha256"].pop(EXPECTED_CONFIG["bf16_reference_tool"])


def _mutation_omit_all_hashes(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["source_sha256"] = {}


def _mutation_add_unexpected_hash(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["source_sha256"]["README.md"] = tool._sha256(repo_root / "README.md")


def _mutation_path_traversal_hash(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["source_sha256"]["docs/../README.md"] = tool._sha256(repo_root / "README.md")


def _mutation_subset_sources(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["config"]["l120_sources"] = result["config"]["l120_sources"][:-1]
    _refresh_derived(result, repo_root, tool)


def _mutation_duplicate_sources(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    sources = result["config"]["l120_sources"]
    sources.append(sources[0])
    _refresh_derived(result, repo_root, tool)


def _mutation_change_bf16_tool(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["config"]["bf16_reference_tool"] = "README.md"


def _mutation_relax_gradient_limit(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["config"]["benchmark"]["gradient_relative_l2_limit"] = 1.0


def _mutation_change_memory_caps(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["config"]["memory_caps_gib_per_rank"] = [1.0, 2.0, 4.0]
    _refresh_derived(result, repo_root, tool)


def _mutation_change_extrapolation_windows(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["config"]["extrapolation_windows"] = [10, 100, 1000]
    _refresh_derived(result, repo_root, tool)


def _mutation_change_task_key(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["task_key"] = "unbound-task"


def _mutation_change_record_count(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["l120_record_count"] = 19


def _mutation_add_record_extra(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["l120_records"][0]["unexpected"] = "accepted-by-legacy"


def _mutation_add_group_extra(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["l120_groups"][0]["unexpected"] = "accepted-by-legacy"


def _mutation_add_summary_extra(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["calibration_summary"]["unexpected"] = "accepted-by-legacy"


def _mutation_add_top_level_extra(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["unexpected"] = "accepted-by-legacy"


def _mutation_zero_gradient_error(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    for case in result["bf16_calibration"]:
        case["gradient_relative_l2"] = 0.0
    _refresh_derived(result, repo_root, tool)


def _mutation_false_forward_flag(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["bf16_calibration"][0]["forward_bitwise_equal"] = False
    _refresh_derived(result, repo_root, tool)


def _mutation_alter_saved_bytes(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    for case in result["bf16_calibration"]:
        for backend_name in ("exact", "split_bf16"):
            backend = case[backend_name]
            backend["saved_bytes"] *= 2
            backend["saved_bytes_per_cell_step"] *= 2
    _refresh_derived(result, repo_root, tool)


def _mutation_inconsistent_timing_ratio(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["bf16_calibration"][0]["backward_time_ratio"] *= 2.0
    _refresh_derived(result, repo_root, tool)


def _mutation_mismatched_loss_flag(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["bf16_calibration"][0]["exact"]["loss"] += 1.0


def _mutation_reorder_cases(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["bf16_calibration"].reverse()
    _refresh_derived(result, repo_root, tool)


def _mutation_duplicate_case(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["bf16_calibration"][-1] = copy.deepcopy(result["bf16_calibration"][0])
    _refresh_derived(result, repo_root, tool)


def _mutation_change_case_shape(result: dict[str, Any], repo_root: Path, tool: Any) -> None:
    result["bf16_calibration"][0]["shape"] = [6, 6, 7]
    _refresh_derived(result, repo_root, tool)


MUTATIONS: list[tuple[str, Callable[[dict[str, Any], Path, Any], None]]] = [
    ("omit_bf16_source_hash", _mutation_omit_bf16_hash),
    ("omit_all_source_hashes", _mutation_omit_all_hashes),
    ("add_unexpected_source_hash", _mutation_add_unexpected_hash),
    ("path_traversal_source_hash", _mutation_path_traversal_hash),
    ("subset_l120_sources", _mutation_subset_sources),
    ("duplicate_l120_sources", _mutation_duplicate_sources),
    ("change_bf16_reference_tool", _mutation_change_bf16_tool),
    ("relax_gradient_limit_config", _mutation_relax_gradient_limit),
    ("change_memory_caps", _mutation_change_memory_caps),
    ("change_extrapolation_windows", _mutation_change_extrapolation_windows),
    ("change_task_key", _mutation_change_task_key),
    ("change_record_count", _mutation_change_record_count),
    ("add_record_extra_field", _mutation_add_record_extra),
    ("add_group_extra_field", _mutation_add_group_extra),
    ("add_summary_extra_field", _mutation_add_summary_extra),
    ("add_top_level_extra_field", _mutation_add_top_level_extra),
    ("zero_gradient_error", _mutation_zero_gradient_error),
    ("false_forward_flag", _mutation_false_forward_flag),
    ("alter_saved_bytes", _mutation_alter_saved_bytes),
    ("inconsistent_timing_ratio", _mutation_inconsistent_timing_ratio),
    ("mismatched_loss_flag", _mutation_mismatched_loss_flag),
    ("reorder_calibration_cases", _mutation_reorder_cases),
    ("duplicate_calibration_case", _mutation_duplicate_case),
    ("change_calibration_shape", _mutation_change_case_shape),
]


def _serialization_controls(result: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    roundtrip = json.loads(json.dumps(result, allow_nan=False))
    reversed_top = dict(reversed(list(roundtrip.items())))
    reversed_hashes = copy.deepcopy(roundtrip)
    reversed_hashes["source_sha256"] = dict(
        reversed(list(reversed_hashes["source_sha256"].items()))
    )
    reversed_backend = copy.deepcopy(roundtrip)
    for case in reversed_backend["bf16_calibration"]:
        case["exact"] = dict(reversed(list(case["exact"].items())))
        case["split_bf16"] = dict(reversed(list(case["split_bf16"].items())))
    return [
        ("original", copy.deepcopy(result)),
        ("json_roundtrip", roundtrip),
        ("reversed_top_level_keys", reversed_top),
        ("reversed_hash_and_backend_keys", reversed_backend),
    ]


def build_audit(result: dict[str, Any], repo_root: Path, tool: Any | None = None) -> dict[str, Any]:
    if tool is None:
        tool = _load_ledger_tool(repo_root)
    controls: list[dict[str, Any]] = []
    for name, candidate in _serialization_controls(result):
        legacy_errors = tool.verify_results(candidate, repo_root)
        strict_errors = verify_ledger(candidate, repo_root, tool)
        controls.append(
            {
                "name": name,
                "legacy_accepted": not legacy_errors,
                "strict_accepted": not strict_errors,
                "legacy_error_count": len(legacy_errors),
                "strict_error_count": len(strict_errors),
            }
        )

    mutations: list[dict[str, Any]] = []
    for name, mutate in MUTATIONS:
        candidate = copy.deepcopy(result)
        mutate(candidate, repo_root, tool)
        legacy_errors = tool.verify_results(candidate, repo_root)
        strict_errors = verify_ledger(candidate, repo_root, tool)
        mutations.append(
            {
                "name": name,
                "legacy_accepted": not legacy_errors,
                "strict_rejected": bool(strict_errors),
                "legacy_error_count": len(legacy_errors),
                "strict_error_count": len(strict_errors),
                "strict_errors_first": strict_errors[:3],
            }
        )

    legacy_false_accepts = sum(row["legacy_accepted"] for row in mutations)
    strict_rejects = sum(row["strict_rejected"] for row in mutations)
    controls_ok = all(row["legacy_accepted"] and row["strict_accepted"] for row in controls)
    base_errors = verify_ledger(result, repo_root, tool)
    passed = (
        not base_errors
        and controls_ok
        and legacy_false_accepts >= 20
        and strict_rejects == len(MUTATIONS)
    )
    return {
        "schema": "tensorlbm.adapp-scale-ledger-strict-audit/v1",
        "task_key": TASK_KEY,
        "artifact": str(LEDGER_RESULTS),
        "artifact_sha256": _canonical_sha256(result),
        "ledger_tool": str(LEDGER_TOOL),
        "ledger_tool_sha256": _sha256(repo_root / LEDGER_TOOL),
        "strict_gate": str(Path(__file__).resolve().relative_to(repo_root.resolve())),
        "calibration_stable_sha256": EXPECTED_CALIBRATION_STABLE_SHA256,
        "strict_gate_sha256": _sha256(Path(__file__).resolve()),
        "source_sha256": result["source_sha256"],
        "predeclared": {
            "mutation_count": len(MUTATIONS),
            "minimum_legacy_false_accepts": 20,
            "required_strict_rejects": len(MUTATIONS),
            "required_controls": len(controls),
            "gradient_relative_l2_limit": GRADIENT_LIMIT,
        },
        "summary": {
            "mutation_count": len(mutations),
            "legacy_false_accepts": legacy_false_accepts,
            "strict_rejects": strict_rejects,
            "control_count": len(controls),
            "controls_accepted": sum(
                row["legacy_accepted"] and row["strict_accepted"] for row in controls
            ),
            "base_error_count": len(base_errors),
            "pass": passed,
        },
        "controls": controls,
        "mutations": mutations,
        "base_errors": base_errors,
    }


def render_markdown(audit: dict[str, Any], replay: dict[str, Any] | None = None) -> str:
    summary = audit["summary"]
    lines = [
        "# Strict provenance audit of the L=120 sharded-AD scale ledger",
        "",
        "## 1. Case and decision",
        "",
        f"The reviewed artifact is `{audit['artifact']}` with canonical SHA-256 "
        f"`{audit['artifact_sha256']}`. The decision is whether its source coverage, "
        "configuration, calibration payload, and derived scale-selection summary are "
        "bound strongly enough to support a SUBOFF AD confirmation-compute choice.",
        "",
        "## 2. Method",
        "",
        "The legacy verifier and the new strict gate were run independently on the same "
        "artifact. Twenty-four predeclared mutations cover omitted or unexpected hashes, "
        "unsafe source paths, source-list substitution, configuration drift, unknown keys, "
        "calibration arithmetic, flags, and case identity. Four serialization-only controls "
        "must remain accepted. The strict gate recomputes all derived sections from the fixed "
        "source set, pins the deterministic calibration fingerprint, and validates calibration "
        "ratios, saved-byte arithmetic, finite fields, and equality flags.",
        "",
        "## 3. Results",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| predeclared mutations | {summary['mutation_count']} |",
        f"| legacy false accepts | {summary['legacy_false_accepts']} |",
        f"| strict rejects | {summary['strict_rejects']} |",
        f"| serialization controls accepted | {summary['controls_accepted']}/{summary['control_count']} |",
        f"| unmodified artifact strict errors | {summary['base_error_count']} |",
        f"| audit decision | {'PASS' if summary['pass'] else 'FAIL'} |",
        "",
        "### Mutation matrix",
        "",
        "| mutation | legacy accepted | strict rejected | first strict error |",
        "|---|---:|---:|---|",
    ]
    for row in audit["mutations"]:
        first = row["strict_errors_first"][0] if row["strict_errors_first"] else "—"
        lines.append(
            f"| {row['name']} | {row['legacy_accepted']} | {row['strict_rejected']} | {first} |"
        )
    lines += [
        "",
        "### Controls",
        "",
        "| control | legacy accepted | strict accepted |",
        "|---|---:|---:|",
    ]
    for row in audit["controls"]:
        lines.append(
            f"| {row['name']} | {row['legacy_accepted']} | {row['strict_accepted']} |"
        )
    if replay is not None:
        lines += [
            "",
            "## 4. Calibration replay",
            "",
            f"Cases replayed: **{replay['cases']}**. Stable-field replay: "
            f"**{replay['pass']}**. Maximum replayed gradient relative L2: "
            f"**{replay.get('max_gradient_relative_l2', 0.0):.9g}**. "
            "Timing fields are intentionally excluded from deterministic replay comparison.",
        ]
    lines += [
        "",
        "## 5. Limitations",
        "",
        "This gate proves internal and source-file consistency for schema v1; it does not "
        "prove that archived performance measurements are experimentally accurate. A coordinated "
        "change to both source data and artifact is a new evidence revision and requires independent "
        "review. No physical field is produced by this provenance audit, so no field cloud map is "
        "applicable; the acceptance matrix is the relevant figure.",
        "",
        "## 6. Error decision",
        "",
        f"The predeclared gate decision is **{'PASS' if summary['pass'] else 'FAIL'}**: "
        f"legacy false accepts {summary['legacy_false_accepts']}/{summary['mutation_count']}, "
        f"strict rejects {summary['strict_rejects']}/{summary['mutation_count']}, controls "
        f"{summary['controls_accepted']}/{summary['control_count']}. The archived maximum "
        "gradient relative L2 is a numerical calibration error, not a SUBOFF engineering "
        "accuracy result; no claim is made that it is below 3% for an engineering coefficient.",
        "",
        "## 7. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/theme-adapp-1230-1945-13_scale_ledger_gate.py --check",
        "PYTHONPATH=src python3 tools/theme-adapp-1230-1945-13_scale_ledger_gate.py --audit --rerun-calibration",
        "PYTHONPATH=src pytest -q tests/test_theme-adapp-1230-1945-13_scale_ledger_gate.py",
        "```",
        "",
        "Independent engineering verification remains pending.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=LEDGER_RESULTS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="verify the ledger artifact")
    action.add_argument("--audit", action="store_true", help="run the predeclared mutation audit")
    parser.add_argument("--rerun-calibration", action="store_true")
    parser.add_argument("--output", type=Path, help="write audit JSON")
    parser.add_argument("--markdown", type=Path, help="write audit Markdown")
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    result = json.loads(args.results.read_text(encoding="utf-8"))
    if args.audit:
        audit = build_audit(result, repo_root)
        replay = (
            replay_calibration(result, repo_root) if args.rerun_calibration else None
        )
        if replay is not None:
            audit["calibration_replay"] = replay
            audit["summary"]["pass"] = bool(audit["summary"]["pass"] and replay["pass"])
        payload = {
            "summary": audit["summary"],
            "calibration_replay": replay,
            "artifact_sha256": audit["artifact_sha256"],
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        if args.markdown:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(render_markdown(audit, replay), encoding="utf-8")
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0 if audit["summary"]["pass"] else 1

    errors = verify_ledger(result, repo_root)
    replay = replay_calibration(result, repo_root) if args.rerun_calibration else None
    payload: dict[str, Any] = {"pass": not errors, "errors": errors}
    if replay is not None:
        payload["calibration_replay"] = replay
        payload["pass"] = bool(payload["pass"] and replay["pass"])
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
