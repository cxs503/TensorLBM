#!/usr/bin/env python3
"""Adversarial mutation and portability audit for the X07 throughput ledger.

The audit does not run a solver.  It mutates one reviewed input at a time in a
temporary copy, measures whether X07 notices the change, and applies an
independent fail-closed gate anchored to a committed SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import platform as py_platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
X07_TOOL = "tools/suboff_accuracy/x07_throughput_ledger.py"
X07_REPORT = "docs/suboff_accuracy/X07_throughput_table.json"
X07_MARKDOWN = "docs/suboff_accuracy/X07_throughput_table.md"
MANIFEST = "docs/suboff_accuracy/X62_x07_input_manifest.json"
AUDIT_JSON = "docs/suboff_accuracy/X62_x07_mutation_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X62_x07_mutation_audit.md"

ANALYSIS = "docs/suboff_accuracy/SP0_analysis.json"
RESULTS = "benchmarks/LBM-SUBOFF-BENCH/results.json"
MULTINODE_FAST = "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json"
MULTINODE_SLOW = "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"
AD_TIMING = "docs/evidence/ad_opt120/timing.json"
GPU_L120 = "docs/evidence/suboff-l120-aff8-low-memory-allocation-r1.json"
GPU_L90 = "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json"
GPU_L80 = "benchmarks/tournament_suboff/evidence/sdaa/suboff_bench1_cumulant_sdaa20.json"

INPUT_PATHS = (
    ANALYSIS,
    RESULTS,
    MULTINODE_FAST,
    MULTINODE_SLOW,
    AD_TIMING,
    GPU_L120,
    GPU_L90,
    GPU_L80,
)
ARCHIVE_PATHS = (
    X07_TOOL,
    X07_REPORT,
    X07_MARKDOWN,
    "tools/suboff_accuracy/x62_x07_mutation_audit.py",
    MANIFEST,
    *INPUT_PATHS,
)

MIN_X07_SILENT = 12
REQUIRED_X62_REJECTIONS = 24


def _change(index: int, field: str, value: Any) -> dict[str, Any]:
    return {"index": index, "field": field, "value": value}


MUTATIONS: tuple[dict[str, Any], ...] = (
    {"id": "source_b1", "category": "source", "changes": [_change(0, "source", GPU_L90)]},
    {"id": "source_b0", "category": "source", "changes": [_change(1, "source", RESULTS)]},
    {"id": "source_fast1", "category": "source", "changes": [_change(2, "source", MULTINODE_SLOW)]},
    {"id": "source_ad", "category": "source", "changes": [_change(5, "source", RESULTS)]},
    {"id": "source_gpu120", "category": "source", "changes": [_change(6, "source", GPU_L90)]},
    {"id": "source_gpu90", "category": "source", "changes": [_change(7, "source", GPU_L120)]},
    {"id": "source_tournament", "category": "source", "changes": [_change(8, "source", RESULTS)]},
    {
        "id": "source_slow_both",
        "category": "source",
        "changes": [
            _change(3, "source", MULTINODE_FAST),
            _change(4, "source", MULTINODE_FAST),
        ],
    },
    {"id": "basis_b1", "category": "basis", "changes": [_change(0, "basis", "extrapolated from tampered mean")]},
    {"id": "basis_fast1", "category": "basis", "changes": [_change(2, "basis", "measured")]},
    {"id": "basis_gpu120", "category": "basis", "changes": [_change(6, "basis", "measured steady state")]},
    {"id": "basis_gpu90", "category": "basis", "changes": [_change(7, "basis", "measured converged")]},
    {"id": "procs_b1", "category": "procs", "changes": [_change(0, "procs", 16)]},
    {"id": "procs_b0", "category": "procs", "changes": [_change(1, "procs", 4)]},
    {"id": "batch_b1", "category": "batch", "changes": [_change(0, "batch", "fast")]},
    {"id": "batch_b0", "category": "batch", "changes": [_change(1, "batch", "slow")]},
    {"id": "cells_b1", "category": "cells_total", "changes": [_change(0, "cells_total", 128000)]},
    {"id": "config_fast1", "category": "configuration", "changes": [_change(2, "configuration", "tampered fast path")]},
    {"id": "steps_slow2", "category": "steps", "changes": [_change(4, "steps", 1000)]},
    {"id": "wall_b1", "category": "wall_s", "changes": [{"index": 0, "field": "wall_s", "op": "multiply", "value": 1.01}]},
    {"id": "sps_b1", "category": "s_per_step", "changes": [{"index": 0, "field": "s_per_step", "op": "multiply", "value": 1.01}]},
    {"id": "procs_fast1", "category": "procs", "changes": [_change(2, "procs", 32)]},
    {"id": "batch_fast1", "category": "batch", "changes": [_change(2, "batch", "slow")]},
    {"id": "L_gpu90", "category": "L", "changes": [_change(7, "L", 91.0)]},
)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_relative(path: str) -> bool:
    candidate = Path(path)
    return bool(path) and not candidate.is_absolute() and ".." not in candidate.parts


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _semantic_report(payload: dict[str, Any]) -> dict[str, Any]:
    comparable = copy.deepcopy(payload)
    comparable.pop("generated_utc", None)
    return comparable


def _semantic_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        _semantic_report(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _relative_error(actual: float, expected: float) -> float:
    denominator = max(abs(actual), abs(expected))
    return 0.0 if denominator == 0.0 else abs(actual - expected) / denominator


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def resolve_pointer(data: Any, pointer: str) -> Any:
    """Resolve RFC 6901, including the distinction between ``""`` and ``"/"``."""
    if pointer == "":
        return data
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("JSON pointer must be empty or start with '/'")
    node = data
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            if not token.isdigit() or (len(token) > 1 and token.startswith("0")):
                raise ValueError(f"invalid array index in pointer: {pointer}")
            node = node[int(token)]
        elif isinstance(node, dict):
            node = node[token]
        else:
            raise ValueError(f"pointer traverses a scalar: {pointer}")
    return node


def _load_x07(repo_root: Path) -> Any:
    path = repo_root / X07_TOOL
    spec = importlib.util.spec_from_file_location("_x62_x07_under_test", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load X07 tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git_head(repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def capture_manifest(repo_root: Path = ROOT) -> dict[str, Any]:
    report_path = repo_root / X07_REPORT
    markdown_path = repo_root / X07_MARKDOWN
    report = _load_json(report_path)
    files = []
    for relative in (*INPUT_PATHS, X07_TOOL, X07_REPORT, X07_MARKDOWN):
        path = repo_root / relative
        files.append(
            {
                "path": relative,
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    return {
        "schema": "suboff-accuracy-x62-x07-input-manifest/v1",
        "generated_utc": _utc(),
        "source_commit": _git_head(repo_root),
        "files": files,
        "x07_report": {
            "path": X07_REPORT,
            "semantic_sha256": _semantic_hash(report),
            "raw_sha256": _sha256(report_path),
        },
        "x07_markdown": {
            "path": X07_MARKDOWN,
            "sha256": _sha256(markdown_path),
        },
        "baseline_summary": copy.deepcopy(report["summary"]),
        "thresholds": {
            "minimum_x07_silent_mutations": MIN_X07_SILENT,
            "required_x62_rejections": REQUIRED_X62_REJECTIONS,
        },
        "limitations": [
            "The manifest is a trust anchor and must be reviewed and committed with the audit.",
            "Hash equality detects changes relative to that anchor; it cannot detect a coordinated rewrite of both data and manifest.",
            "No solver, resistance accuracy, stationarity, or hardware ranking is validated.",
        ],
    }


def _check_manifest_files(repo_root: Path, manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for entry in manifest.get("files", []):
        relative = entry.get("path")
        if not isinstance(relative, str) or not _safe_relative(relative):
            errors.append(f"unsafe manifest path: {relative!r}")
            continue
        if relative in seen:
            errors.append(f"duplicate manifest path: {relative}")
        seen.add(relative)
        path = repo_root / relative
        if not path.is_file():
            errors.append(f"missing manifest input: {relative}")
            continue
        actual = _sha256(path)
        if actual != entry.get("sha256"):
            errors.append(f"input hash mismatch: {relative}")
    required = set(INPUT_PATHS) | {X07_TOOL, X07_REPORT, X07_MARKDOWN}
    if seen != required:
        errors.append("manifest file set does not match the reviewed input set")
    return errors


def _check_record_bindings(
    repo_root: Path, report: dict[str, Any], analysis: dict[str, Any]
) -> tuple[list[str], int]:
    errors: list[str] = []
    checks = 0
    records = report.get("records")
    if not isinstance(records, list):
        return ["records must be a list"], 0
    for position, record in enumerate(records):
        prefix = f"records[{position}]"
        pointer = record.get("analysis_pointer")
        try:
            raw = resolve_pointer(analysis, pointer)
        except Exception as exc:
            errors.append(f"{prefix}: invalid analysis_pointer ({type(exc).__name__})")
            continue
        if not isinstance(raw, dict):
            errors.append(f"{prefix}: analysis_pointer does not resolve to an object")
            continue
        bindings = {
            "hardware_class": "class",
            "hull_cells_L": "L",
            "configuration": "configuration",
            "batch": "batch",
            "procs": "procs",
            "cells_total": "cells_total",
            "steps": "steps",
            "s_per_step": "s_per_step",
            "wall_s": "wall_s",
            "basis": "basis",
            "source": "source",
        }
        for output_field, raw_field in bindings.items():
            expected = raw.get(raw_field)
            actual = record.get(output_field)
            if raw_field == "L":
                try:
                    equal = _number(actual, output_field) == _number(expected, raw_field)
                except ValueError:
                    equal = False
            else:
                equal = actual == expected
            if not equal:
                errors.append(f"{prefix}: {output_field} is not bound to SP0 {raw_field}")
        raw_checks = record.get("raw_checks")
        if not isinstance(raw_checks, list) or not raw_checks:
            errors.append(f"{prefix}: raw_checks must be a non-empty list")
            continue
        for check_index, check in enumerate(raw_checks):
            checks += 1
            cprefix = f"{prefix}.raw_checks[{check_index}]"
            source = check.get("source")
            if source != record.get("source"):
                errors.append(f"{cprefix}: source does not match record source")
            if not isinstance(source, str) or not _safe_relative(source):
                errors.append(f"{cprefix}: unsafe source path")
                continue
            source_path = repo_root / source
            if not source_path.is_file():
                errors.append(f"{cprefix}: missing source {source}")
                continue
            if _sha256(source_path) != check.get("source_sha256"):
                errors.append(f"{cprefix}: source hash mismatch")
            pointer = check.get("pointer")
            try:
                raw_value = resolve_pointer(_load_json(source_path), pointer)
            except Exception as exc:
                errors.append(f"{cprefix}: invalid pointer ({type(exc).__name__})")
                continue
            try:
                raw_number = _number(raw_value, "raw_value")
                scale = _number(check.get("scale"), "scale")
                expected = _number(check.get("expected_value"), "expected_value")
                ledger = _number(check.get("ledger_value"), "ledger_value")
                field_value = _number(record.get(check.get("field")), "field value")
            except ValueError as exc:
                errors.append(f"{cprefix}: {exc}")
                continue
            if scale <= 0.0:
                errors.append(f"{cprefix}: scale must be positive")
            if not math.isclose(expected, raw_number * scale, rel_tol=1.0e-12, abs_tol=0.0):
                errors.append(f"{cprefix}: expected_value is not raw_value*scale")
            if ledger != field_value:
                errors.append(f"{cprefix}: ledger_value is not bound to record field")
            relerr = _relative_error(field_value, raw_number * scale)
            if not math.isclose(relerr, _number(check.get("relative_error"), "relative_error"), rel_tol=1.0e-12, abs_tol=0.0):
                errors.append(f"{cprefix}: relative_error is inconsistent")
            threshold = _number(report["inputs"]["arithmetic_threshold"], "threshold")
            expected_passed = relerr <= threshold
            if bool(check.get("passed")) != expected_passed:
                errors.append(f"{cprefix}: passed flag is inconsistent")
            if expected_passed and check.get("error") is not None:
                errors.append(f"{cprefix}: passed check carries an error")
            if not expected_passed and check.get("error") is None:
                errors.append(f"{cprefix}: failed check has no error")
    return errors, checks


def _check_arithmetic_and_summary(report: dict[str, Any]) -> tuple[list[str], int]:
    errors: list[str] = []
    records = report["records"]
    threshold = _number(report["inputs"]["arithmetic_threshold"], "threshold")
    target_steps = report["inputs"]["target_steps"]
    arithmetic_failed = 0
    raw_failed = 0
    max_arithmetic = 0.0
    max_raw = 0.0
    for index, record in enumerate(records):
        expected_wall = _number(record["s_per_step"], "s_per_step") * _number(record["steps"], "steps")
        relerr = _relative_error(_number(record["wall_s"], "wall_s"), expected_wall)
        passed = relerr <= threshold
        arithmetic_failed += int(not passed)
        max_arithmetic = max(max_arithmetic, relerr)
        arithmetic = record["arithmetic"]
        if arithmetic.get("passed") != passed:
            errors.append(f"records[{index}]: arithmetic passed flag mismatch")
        if not math.isclose(arithmetic.get("expected_wall_s"), expected_wall, rel_tol=1.0e-12, abs_tol=0.0):
            errors.append(f"records[{index}]: arithmetic expected_wall_s mismatch")
        if not math.isclose(arithmetic.get("relative_error"), relerr, rel_tol=1.0e-12, abs_tol=0.0):
            errors.append(f"records[{index}]: arithmetic relative_error mismatch")
        projection = record["projection"]
        projected_wall = _number(record["s_per_step"], "s_per_step") * target_steps
        if projection.get("target_steps") != target_steps:
            errors.append(f"records[{index}]: projection target_steps mismatch")
        if not math.isclose(projection.get("wall_s"), projected_wall, rel_tol=1.0e-12, abs_tol=0.0):
            errors.append(f"records[{index}]: projection wall_s mismatch")
        if not math.isclose(projection.get("wall_h"), projected_wall / 3600.0, rel_tol=1.0e-12, abs_tol=0.0):
            errors.append(f"records[{index}]: projection wall_h mismatch")
        procs = record["procs"]
        expected_core_hours = None if procs is None else projected_wall / 3600.0 * procs
        if expected_core_hours is None:
            if projection.get("core_hours") is not None:
                errors.append(f"records[{index}]: core_hours should be null")
        elif not math.isclose(projection.get("core_hours"), expected_core_hours, rel_tol=1.0e-12, abs_tol=0.0):
            errors.append(f"records[{index}]: core_hours mismatch")
        for check in record["raw_checks"]:
            raw_failed += int(not check["passed"])
            max_raw = max(max_raw, _number(check["relative_error"], "relative_error"))
    summary = report["summary"]
    expected_summary = {
        "n_records": len(records),
        "n_raw_checks": sum(len(record["raw_checks"]) for record in records),
        "n_arithmetic_passed": len(records) - arithmetic_failed,
        "n_arithmetic_failed": arithmetic_failed,
        "n_raw_passed": sum(len(record["raw_checks"]) for record in records) - raw_failed,
        "n_raw_failed": raw_failed,
        "max_arithmetic_relative_error": max_arithmetic,
        "max_raw_pointer_relative_error": max_raw,
        "all_checks_passed": arithmetic_failed == 0 and raw_failed == 0,
    }
    for key, expected in expected_summary.items():
        actual = summary.get(key)
        if isinstance(expected, float):
            try:
                equal = math.isclose(_number(actual, key), expected, rel_tol=1.0e-12, abs_tol=0.0)
            except ValueError:
                equal = False
        else:
            equal = actual == expected
        if not equal:
            errors.append(f"summary.{key} mismatch")
    return errors, sum(len(record["raw_checks"]) for record in records)


def _check_scaling(repo_root: Path, report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    groups = report.get("scaling_groups")
    if not isinstance(groups, list) or len(groups) != 1:
        return ["scaling_groups must contain exactly one reviewed group"]
    group = groups[0]
    baseline_candidates = [
        record for record in report["records"]
        if record["procs"] == group.get("baseline_procs")
        and record["source"] == group.get("source")
        and math.isclose(record["s_per_step"], group.get("baseline_s_per_step"), rel_tol=0.0, abs_tol=1.0e-15)
    ]
    candidate_candidates = [
        record for record in report["records"]
        if record["procs"] == group.get("candidate_procs")
        and record["source"] == group.get("source")
        and math.isclose(record["s_per_step"], group.get("candidate_s_per_step"), rel_tol=0.0, abs_tol=1.0e-15)
    ]
    if len(baseline_candidates) != 1 or len(candidate_candidates) != 1:
        return ["scaling endpoints are not uniquely bound to report records"]
    baseline = baseline_candidates[0]
    candidate = candidate_candidates[0]
    for field in ("hardware_class", "hull_cells_L", "batch", "source"):
        if baseline[field] != candidate[field]:
            errors.append(f"scaling endpoints differ in {field}")
    speedup = baseline["s_per_step"] / candidate["s_per_step"]
    process_ratio = candidate["procs"] / baseline["procs"]
    efficiency = speedup / process_ratio
    if not math.isclose(group.get("speedup"), speedup, rel_tol=1.0e-12, abs_tol=0.0):
        errors.append("scaling speedup mismatch")
    if not math.isclose(group.get("efficiency"), efficiency, rel_tol=1.0e-12, abs_tol=0.0):
        errors.append("scaling efficiency mismatch")
    source = group.get("source")
    if not isinstance(source, str) or not _safe_relative(source):
        return errors + ["scaling source path is unsafe"]
    source_path = repo_root / source
    if not source_path.is_file():
        return errors + ["scaling source is missing"]
    if _sha256(source_path) != group.get("source_sha256"):
        errors.append("scaling source hash mismatch")
    source_data = _load_json(source_path)
    for key, pointer in (("speedup", "/speedup_vs_single_node"), ("efficiency", "/efficiency")):
        try:
            raw_value = _number(resolve_pointer(source_data, pointer), key)
        except Exception as exc:
            errors.append(f"scaling source {key} pointer invalid ({type(exc).__name__})")
            continue
        if not math.isclose(group.get("source_reported", {}).get(key), raw_value, rel_tol=0.0, abs_tol=1.0e-15):
            errors.append(f"scaling source_reported {key} mismatch")
    return errors


def check(
    repo_root: Path = ROOT,
    manifest_path: Path | None = None,
    report_path: Path | None = None,
    markdown_path: Path | None = None,
) -> dict[str, Any]:
    manifest_path = manifest_path or repo_root / MANIFEST
    report_path = report_path or repo_root / X07_REPORT
    markdown_path = markdown_path or repo_root / X07_MARKDOWN
    errors = _check_manifest_files(repo_root, _load_json(manifest_path))
    if errors:
        return {"ok": False, "errors": errors, "n_independent_checks": 0}
    manifest = _load_json(manifest_path)
    report = _load_json(report_path)
    if _semantic_hash(report) != manifest["x07_report"]["semantic_sha256"]:
        errors.append("X07 report semantic hash mismatch")
    if _sha256(report_path) != manifest["x07_report"]["raw_sha256"]:
        errors.append("X07 report raw hash mismatch")
    if _sha256(markdown_path) != manifest["x07_markdown"]["sha256"]:
        errors.append("X07 markdown hash mismatch")
    if errors:
        return {"ok": False, "errors": errors, "n_independent_checks": 0}
    analysis = _load_json(repo_root / ANALYSIS)
    binding_errors, n_raw_checks = _check_record_bindings(repo_root, report, analysis)
    errors.extend(binding_errors)
    arithmetic_errors, n_arithmetic_checks = _check_arithmetic_and_summary(report)
    errors.extend(arithmetic_errors)
    errors.extend(_check_scaling(repo_root, report))
    return {
        "ok": not errors,
        "errors": errors,
        "n_independent_checks": n_raw_checks + n_arithmetic_checks + len(report.get("scaling_groups", [])),
        "n_records": len(report.get("records", [])),
        "n_raw_checks": n_raw_checks,
    }


def _copy_inputs(repo_root: Path, destination: Path) -> None:
    for relative in INPUT_PATHS:
        source = repo_root / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _apply_mutation(base_analysis: dict[str, Any], mutation: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(base_analysis)
    for change in mutation["changes"]:
        target = mutated["compute_budget"][change["index"]]
        if change.get("op") == "multiply":
            target[change["field"]] = target[change["field"]] * change["value"]
        else:
            target[change["field"]] = copy.deepcopy(change["value"])
    return mutated


def _signature(summary: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "n_arithmetic_failed",
        "n_raw_failed",
        "max_arithmetic_relative_error",
        "max_raw_pointer_relative_error",
    )
    return {key: summary[key] for key in keys}


def _run_mutation(
    repo_root: Path,
    x07: Any,
    mutation: dict[str, Any],
    baseline_signature: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="x62_mutation_") as temporary:
        root = Path(temporary)
        _copy_inputs(repo_root, root)
        base_analysis = _load_json(repo_root / ANALYSIS)
        mutated = _apply_mutation(base_analysis, mutation)
        (root / ANALYSIS).write_text(_dump_json(mutated), encoding="utf-8")
        x07_result: dict[str, Any] = {"build_ok": False, "silent_accept": False}
        try:
            report = x07.build_report(root)
            signature = _signature(report["summary"])
            x07_result = {
                "build_ok": True,
                "silent_accept": signature == baseline_signature,
                "signature": signature,
                "summary": report["summary"],
            }
            report_path = root / X07_REPORT
            markdown_path = root / X07_MARKDOWN
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(x07.render_json(report), encoding="utf-8")
            markdown_path.write_text(x07.render_md(report), encoding="utf-8")
            manifest_path = root / MANIFEST
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(_dump_json(manifest), encoding="utf-8")
            x62_result = check(root, manifest_path, report_path, markdown_path)
        except Exception as exc:
            x07_result["error"] = f"{type(exc).__name__}: {exc}"
            x62_result = {"ok": False, "errors": ["X07 build failed before X62 check"], "n_independent_checks": 0}
    return {
        "id": mutation["id"],
        "category": mutation["category"],
        "changes": mutation["changes"],
        "x07": x07_result,
        "x62": {
            "ok": x62_result["ok"],
            "rejected": not x62_result["ok"],
            "n_independent_checks": x62_result.get("n_independent_checks", 0),
            "first_error": (x62_result.get("errors") or [None])[0],
        },
        "wall_s": time.monotonic() - started,
    }


def _redact_temporary_paths(text: str, *paths: Path) -> str:
    for path in sorted(paths, key=lambda item: len(str(item)), reverse=True):
        text = text.replace(str(path), "<archive>")
    return text


def _archive_portability(repo_root: Path) -> dict[str, Any]:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="x62_archive_") as temporary:
        root = Path(temporary)
        archive_path = root / "source.tar"
        with archive_path.open("wb") as stream:
            completed = subprocess.run(
                ["git", "archive", "HEAD", *ARCHIVE_PATHS],
                cwd=repo_root,
                check=False,
                stdout=stream,
                stderr=subprocess.PIPE,
            )
        if completed.returncode != 0:
            return {
                "x07_rc": None,
                "x62_rc": None,
                "error": _redact_temporary_paths(
                    completed.stderr.decode("utf-8", errors="replace")[-500:], root, repo_root
                ),
                "wall_s": time.monotonic() - started,
            }
        extracted = root / "extracted"
        extracted.mkdir()
        with tarfile.open(archive_path) as archive:
            archive.extractall(extracted)
        x07 = subprocess.run(
            [sys.executable, str(extracted / X07_TOOL), "--check"],
            cwd=extracted,
            check=False,
            capture_output=True,
            text=True,
        )
        x62 = subprocess.run(
            [
                sys.executable,
                str(extracted / "tools/suboff_accuracy/x62_x07_mutation_audit.py"),
                "check",
                "--repo-root",
                str(extracted),
            ],
            cwd=extracted,
            check=False,
            capture_output=True,
            text=True,
        )
        return {
            "x07_rc": x07.returncode,
            "x07_tail": _redact_temporary_paths((x07.stdout + x07.stderr)[-500:], extracted, root),
            "x62_rc": x62.returncode,
            "x62_tail": _redact_temporary_paths((x62.stdout + x62.stderr)[-500:], extracted, root),
            "wall_s": time.monotonic() - started,
        }


def run_audit(repo_root: Path = ROOT) -> dict[str, Any]:
    started = time.monotonic()
    x07 = _load_x07(repo_root)
    baseline_report = x07.build_report(repo_root)
    baseline_signature = _signature(baseline_report["summary"])
    manifest = capture_manifest(repo_root)
    baseline_check = check(repo_root)
    mutation_results = [
        _run_mutation(repo_root, x07, mutation, baseline_signature, manifest)
        for mutation in MUTATIONS
    ]
    archive = _archive_portability(repo_root)
    n_x07_silent = sum(result["x07"]["silent_accept"] for result in mutation_results)
    n_x07_detected = len(mutation_results) - n_x07_silent
    n_x62_rejected = sum(result["x62"]["rejected"] for result in mutation_results)
    thresholds_passed = (
        baseline_check["ok"]
        and n_x07_silent >= MIN_X07_SILENT
        and n_x62_rejected == REQUIRED_X62_REJECTIONS
        and archive.get("x07_rc") not in (None, 0)
        and archive.get("x62_rc") == 0
    )
    return {
        "schema": "suboff-accuracy-x62-x07-mutation-audit/v1",
        "generated_utc": _utc(),
        "source_commit": _git_head(repo_root),
        "python_version": py_platform.python_version(),
        "scope": {
            "n_mutations": len(MUTATIONS),
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
        },
        "baseline": {
            "x07_check_ok": baseline_check["ok"],
            "x07_summary": baseline_report["summary"],
            "discrepancy_signature": baseline_signature,
            "x62_check": baseline_check,
        },
        "thresholds": {
            "minimum_x07_silent": MIN_X07_SILENT,
            "required_x62_rejections": REQUIRED_X62_REJECTIONS,
            "archive_x07_must_fail": True,
            "archive_x62_must_pass": True,
        },
        "results": mutation_results,
        "summary": {
            "n_mutations": len(mutation_results),
            "n_x07_silent": n_x07_silent,
            "n_x07_detected": n_x07_detected,
            "n_x62_rejected": n_x62_rejected,
            "x07_silent_rate": n_x07_silent / len(mutation_results),
            "thresholds_passed": thresholds_passed,
        },
        "archive_portability": archive,
        "resource": {
            "wall_s": time.monotonic() - started,
            "remote_node_hours": 0.0,
            "gpu_jobs": 0,
        },
        "limitations": [
            "The audit challenges one reviewed X07 input snapshot; it is not a solver benchmark.",
            "X07 silent acceptance means no new arithmetic/raw-pointer discrepancy relative to the two known rounding failures.",
            "The X62 manifest is a trust anchor; coordinated replacement of data and manifest requires independent review.",
            "No C_T, stationarity, grid convergence, or hardware ranking claim is made.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    baseline = payload["baseline"]
    archive = payload["archive_portability"]
    lines = [
        "# X62 — X07 吞吐账语义突变与归档可移植性审计",
        "",
        "## 1 案例与背景",
        "",
        "审计对象是 X07 的 9 条 SUBOFF 吞吐记录、18 条原始指针检查与唯一慢批 L=240 缩放组。"
        "本单不运行求解器，不产生阻力、定常性或硬件优劣结论。",
        "",
        "## 2 方法",
        "",
        "在临时副本中对 SP0 输入施加 24 个预声明单点/组合语义突变；X07 的“静默接受”定义为构建成功且"
        "算术/原始指针失败签名与基线完全一致。X62 使用已提交 SHA-256 清单、RFC 6901 指针解析、"
        "SP0↔报告字段绑定、原始指针重算、汇总重算与缩放重算。另以无 `.git` 的源码归档分别运行 X07 与 X62。",
        "",
        "## 3 结果",
        "",
        f"- X07 基线：{baseline['x07_summary']['n_arithmetic_passed']}/{baseline['x07_summary']['n_records']} 算术通过，"
        f"{baseline['x07_summary']['n_raw_passed']}/{baseline['x07_summary']['n_raw_checks']} 原始指针通过；已知失败保留。",
        f"- X07 静默接受：**{summary['n_x07_silent']}/{summary['n_mutations']}**；检出 {summary['n_x07_detected']}/{summary['n_mutations']}。",
        f"- X62 拒绝：**{summary['n_x62_rejected']}/{summary['n_mutations']}**。",
        f"- 无 `.git` 归档：X07 `--check` rc={archive.get('x07_rc')}；X62 `check` rc={archive.get('x62_rc')}。",
        f"- 预声明门全部满足：**{summary['thresholds_passed']}**。",
        "",
        "| 突变 | 类别 | X07 静默接受 | X62 拒绝 | X62 首个证据 |",
        "|---|---|---:|---:|---|",
    ]
    for result in payload["results"]:
        lines.append(
            f"| {result['id']} | {result['category']} | {result['x07']['silent_accept']} | "
            f"{result['x62']['rejected']} | {result['x62']['first_error'] or '—'} |"
        )
    lines.extend(
        [
            "",
            "## 4 误差判定",
            "",
            "本单没有 C_T 实验基准，因此“是否 <3%”不适用。审计判据为：X07 静默接受数 ≥12、"
            "X62 拒绝数 =24、归档中 X07 失败且 X62 通过；实测结果见上。",
            "",
            "## 5 注意点与适用范围",
            "",
            "- X07 的原始指针检查能发现数值字段变化，但 source、basis、procs、batch、cells_total 与部分 configuration "
            "变化可不增加失败签名。",
            "- X07 的 `source_commit` 依赖 Git 元数据；无 `.git` 归档中变为 null，导致 `--check` 非零。",
            "- X62 的哈希清单是信任锚；若数据与清单被协同重写，必须由独立复核重新建立基线。",
            "- 纯静态审计无场量云图；本报告不附图像，因为没有求解器场数据。",
            "",
            "## 6 处置",
            "",
            "X07 作为只读吞吐账可 approve with notes；若被下游当作 fail-closed 证据门，应 request changes。"
            "X62 门与证据待独立复核。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    capture = subparsers.add_parser("capture", help="write the reviewed input manifest")
    capture.add_argument("--repo-root", type=Path, default=ROOT)
    capture.add_argument("--output", type=Path, default=ROOT / MANIFEST)
    check_parser = subparsers.add_parser("check", help="apply the independent fail-closed gate")
    check_parser.add_argument("--repo-root", type=Path, default=ROOT)
    check_parser.add_argument("--manifest", type=Path)
    check_parser.add_argument("--report", type=Path)
    check_parser.add_argument("--markdown", type=Path)
    audit = subparsers.add_parser("audit", help="run all mutations and the archive check")
    audit.add_argument("--repo-root", type=Path, default=ROOT)
    audit.add_argument("--output", type=Path, default=ROOT / AUDIT_JSON)
    audit.add_argument("--markdown", type=Path, default=ROOT / AUDIT_MARKDOWN)
    args = parser.parse_args(argv)

    if args.command == "capture":
        payload = capture_manifest(args.repo_root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(_dump_json(payload), encoding="utf-8")
        print(f"X62 manifest: {len(payload['files'])} files")
        return 0
    if args.command == "check":
        result = check(args.repo_root, args.manifest, args.report, args.markdown)
        print(_dump_json(result), end="")
        return 0 if result["ok"] else 1
    payload = run_audit(args.repo_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(_dump_json(payload), encoding="utf-8")
    args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "X62 audit: "
        f"X07 silent={payload['summary']['n_x07_silent']}/{payload['summary']['n_mutations']}, "
        f"X62 rejected={payload['summary']['n_x62_rejected']}/{payload['summary']['n_mutations']}, "
        f"archive rc={payload['archive_portability'].get('x07_rc')}/{payload['archive_portability'].get('x62_rc')}, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
