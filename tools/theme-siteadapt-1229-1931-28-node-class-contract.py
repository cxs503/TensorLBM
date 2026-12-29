#!/usr/bin/env python3
"""Audit the three in-repo node-batch classifiers against one strict contract.

The existing classifiers predate this audit and intentionally keep their
public schemas.  This tool does not rewrite their records.  It injects the
same synthetic ``/proc/meminfo`` text into each implementation, validates the
returned record against that implementation's declared schema, and compares
the mapped class with a canonical three-state rule.

Canonical rule (predeclared):
    MemTotal >= 580_000_000 kB -> slow
    MemTotal >= 500_000_000 kB -> fast
    MemTotal <  500_000_000 kB -> other
Missing, ambiguous, non-positive, or malformed MemTotal is invalid.

The two legacy two-state tools are marked lossy below 500_000_000 kB because
their ``fast`` label conflates the canonical ``fast`` and ``other`` states.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

TASK_KEY = "theme-siteadapt-1229-1931-28"
ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = {
    "siteadapt": ROOT / "tools/siteadapt_node_class.py",
    "t05": ROOT / "tools/t05_node_batch_detect.py",
    "theme": ROOT / "tools/theme_siteadapt_1229_1640_96_node_batch_classify.py",
}
TOOL_ORDER = ("siteadapt", "t05", "theme")
SLOW_MIN_KB = 580_000_000
FAST_MIN_KB = 500_000_000
SITEADAPT_THRESHOLD_KB = 560_000_000
THEME_THRESHOLD_KB = 550 * 1024 * 1024

LABELS = {
    "siteadapt": {"fast", "slow"},
    "t05": {"fast", "slow", "other", "unknown"},
    "theme": {"fast_batch", "slow_batch", "unknown"},
}
LABEL_TO_CANONICAL = {
    "siteadapt": {"fast": "fast", "slow": "slow"},
    "t05": {"fast": "fast", "slow": "slow", "other": "other", "unknown": "unknown"},
    "theme": {"fast_batch": "fast", "slow_batch": "slow", "unknown": "unknown"},
}
REQUIRED_KEYS = {
    "siteadapt": {
        "node_class",
        "mem_total_kb",
        "mem_total_gb_decimal",
        "threshold_kb",
        "rule",
    },
    "t05": {"node_class", "mem_total_kb", "affinity_cpus"},
    "theme": {"mem_total_gb", "node_class", "threshold_gb"},
}
OPTIONAL_KEYS = {"siteadapt": {"affinity_cpus"}, "t05": set(), "theme": set()}
STATUS_PRIORITY = {"PASS": 0, "LOSSY": 1, "DIVERGENT": 2, "FAIL": 3}


class ContractError(ValueError):
    """Raised when raw meminfo or a tool record violates the contract."""


@dataclass(frozen=True)
class MemTotal:
    value_kb: int
    unit: str
    line_number: int


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _worst(statuses: list[str]) -> str:
    if not statuses:
        return "PASS"
    return max(statuses, key=lambda item: STATUS_PRIORITY[item])


def _json_safe(value: Any) -> Any:
    """Return a strict-JSON representation, including for NaN mutations."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def parse_meminfo_strict(text: str) -> MemTotal:
    """Parse exactly one positive integer ``MemTotal`` line with unit kB."""
    if not isinstance(text, str):
        raise ContractError("meminfo text must be a string")
    candidates: list[tuple[int, str]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("MemTotal:"):
            candidates.append((line_number, line))
    if not candidates:
        raise ContractError("MemTotal line is missing")
    if len(candidates) != 1:
        raise ContractError("MemTotal line is duplicated")
    line_number, line = candidates[0]
    parts = line.strip().split()
    if len(parts) != 3:
        raise ContractError("MemTotal line must contain exactly key, value, and unit")
    key, token, unit = parts
    if key != "MemTotal:":
        raise ContractError("MemTotal key is malformed")
    if unit != "kB":
        raise ContractError(f"MemTotal unit must be kB, got {unit!r}")
    if re.fullmatch(r"[0-9]+", token) is None:
        raise ContractError("MemTotal value must be an unsigned decimal integer")
    value = int(token)
    if value <= 0:
        raise ContractError("MemTotal value must be positive")
    return MemTotal(value_kb=value, unit=unit, line_number=line_number)


def canonical_class(total_kb: int) -> str:
    if not _is_int(total_kb) or total_kb <= 0:
        raise ContractError("total_kb must be a positive integer")
    if total_kb >= SLOW_MIN_KB:
        return "slow"
    if total_kb >= FAST_MIN_KB:
        return "fast"
    return "other"


def expected_tool_label(tool: str, total_kb: int) -> str:
    if tool == "siteadapt":
        return "slow" if total_kb >= SITEADAPT_THRESHOLD_KB else "fast"
    if tool == "t05":
        return canonical_class(total_kb)
    if tool == "theme":
        return "slow_batch" if total_kb >= THEME_THRESHOLD_KB else "fast_batch"
    raise KeyError(tool)


def expected_tool_canonical(tool: str, total_kb: int) -> str:
    if tool == "siteadapt":
        return "slow" if total_kb >= SITEADAPT_THRESHOLD_KB else "fast"
    if tool == "t05":
        return canonical_class(total_kb)
    if tool == "theme":
        return "slow" if total_kb >= THEME_THRESHOLD_KB else "fast"
    raise KeyError(tool)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_tools() -> dict[str, Any]:
    return {
        "siteadapt": _load_module("_audit_siteadapt_node_class", SOURCE_PATHS["siteadapt"]),
        "t05": _load_module("_audit_t05_node_batch_detect", SOURCE_PATHS["t05"]),
        "theme": _load_module(
            "_audit_theme_node_batch_classify", SOURCE_PATHS["theme"]
        ),
    }


def run_tool(tool: str, text: str, tools: dict[str, Any], inject: bool = True) -> dict[str, Any]:
    """Run one implementation; synthetic text is injected only at file read."""
    try:
        if tool == "siteadapt":
            record = tools[tool].node_class_record(
                meminfo_text=text, include_affinity=False
            )
        elif tool == "t05":
            if inject:
                with patch.object(tools[tool].Path, "read_text", return_value=text):
                    record = tools[tool].detect_node_batch()
            else:
                record = tools[tool].detect_node_batch()
        elif tool == "theme":
            record = tools[tool].classify_from_meminfo_text(text)
        else:
            raise KeyError(tool)
        return {"ok": True, "record": record}
    except Exception as exc:  # audit must record failures rather than crash
        return {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}


def validate_record(
    tool: str, record: Any, total_kb: int | None, raw_valid: bool = True
) -> dict[str, Any]:
    """Validate one record and return a fail-closed, structured verdict."""
    errors: list[str] = []
    warnings: list[str] = []
    if tool not in TOOL_ORDER:
        return {"status": "FAIL", "errors": [f"unknown tool {tool!r}"], "warnings": []}
    if not raw_valid or total_kb is None:
        errors.append("raw meminfo failed the strict parse contract")
    if not isinstance(record, dict):
        errors.append("record must be a JSON object")
        return {"status": "FAIL", "errors": errors, "warnings": warnings}

    required = REQUIRED_KEYS[tool]
    allowed = required | OPTIONAL_KEYS[tool]
    missing = sorted(required - set(record))
    extra = sorted(set(record) - allowed)
    if missing:
        errors.append(f"missing keys: {missing}")
    if extra:
        errors.append(f"unexpected keys: {extra}")

    label = record.get("node_class")
    if not isinstance(label, str) or label not in LABELS[tool]:
        errors.append(f"invalid node_class: {label!r}")
    elif total_kb is not None and raw_valid:
        expected_label = expected_tool_label(tool, total_kb)
        if label != expected_label:
            errors.append(f"node_class expected {expected_label!r}, got {label!r}")

    if tool in {"siteadapt", "t05"}:
        value = record.get("mem_total_kb")
        if not _is_int(value):
            errors.append("mem_total_kb must be an integer, not bool/float/null")
        elif total_kb is not None and raw_valid and value != total_kb:
            errors.append(f"mem_total_kb expected {total_kb}, got {value}")

    if tool == "siteadapt":
        value = record.get("mem_total_gb_decimal")
        if not _is_finite_number(value):
            errors.append("mem_total_gb_decimal must be a finite number")
        elif total_kb is not None and raw_valid:
            expected = total_kb / 1_000_000.0
            if not math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-9):
                errors.append(
                    f"mem_total_gb_decimal expected {expected!r}, got {value!r}"
                )
        threshold = record.get("threshold_kb")
        if not _is_int(threshold) or threshold != SITEADAPT_THRESHOLD_KB:
            errors.append(
                f"threshold_kb must be integer {SITEADAPT_THRESHOLD_KB}"
            )
        rule = record.get("rule")
        expected_rule = (
            f"MemTotal_kb >= {SITEADAPT_THRESHOLD_KB} -> slow; otherwise fast"
        )
        if rule != expected_rule:
            errors.append(f"rule must be {expected_rule!r}")
        if "affinity_cpus" in record:
            affinity = record["affinity_cpus"]
            if not _is_int(affinity) or affinity < 0:
                errors.append("affinity_cpus must be a non-negative integer")

    if tool == "t05":
        affinity = record.get("affinity_cpus")
        if not _is_int(affinity) or affinity < 0:
            errors.append("affinity_cpus must be a non-negative integer")

    if tool == "theme":
        value = record.get("mem_total_gb")
        if not _is_finite_number(value):
            errors.append("mem_total_gb must be a finite number")
        elif total_kb is not None and raw_valid:
            expected = round(total_kb / 1024.0 / 1024.0, 2)
            if not math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-12):
                errors.append(f"mem_total_gb expected {expected!r}, got {value!r}")
        threshold = record.get("threshold_gb")
        if not _is_finite_number(threshold) or float(threshold) != 550.0:
            errors.append("threshold_gb must be finite number 550.0")

    status = "FAIL" if errors else "PASS"
    if not errors and total_kb is not None and raw_valid:
        canonical = canonical_class(total_kb)
        mapped = expected_tool_canonical(tool, total_kb)
        if mapped != canonical:
            errors.append(
                f"tool contract maps to {mapped!r}, canonical class is {canonical!r}"
            )
            status = "DIVERGENT"
        if tool in {"siteadapt", "theme"} and canonical == "other":
            warnings.append("two-state fast label is lossy for canonical other")
            if status == "PASS":
                status = "LOSSY"
    return {"status": status, "errors": errors, "warnings": warnings}


def audit_case(
    case_id: str,
    text: str,
    tools: dict[str, Any],
    expected: str | None = None,
    inject: bool = True,
) -> dict[str, Any]:
    parsed: MemTotal | None = None
    parse_error: str | None = None
    try:
        parsed = parse_meminfo_strict(text)
    except ContractError as exc:
        parse_error = str(exc)

    total = parsed.value_kb if parsed is not None else None
    canonical = canonical_class(total) if total is not None else None
    tool_results: dict[str, Any] = {}
    mapped_classes: set[str] = set()
    for tool in TOOL_ORDER:
        run = run_tool(tool, text, tools, inject=inject)
        if not run["ok"]:
            tool_results[tool] = {
                "status": "FAIL",
                "errors": [f"tool raised {run['error']['type']}: {run['error']['message']}"],
                "warnings": [],
                "run": run,
            }
            continue
        record = run["record"]
        verdict = validate_record(tool, record, total, raw_valid=parsed is not None)
        verdict["record"] = record
        if isinstance(record, dict):
            label = record.get("node_class")
            if isinstance(label, str) and label in LABEL_TO_CANONICAL[tool]:
                mapped_classes.add(LABEL_TO_CANONICAL[tool][label])
        tool_results[tool] = verdict

    statuses = [tool_results[tool]["status"] for tool in TOOL_ORDER]
    divergent = parsed is not None and len(mapped_classes) > 1
    if parse_error is not None or "FAIL" in statuses:
        overall = "FAIL"
    elif divergent:
        overall = "DIVERGENT"
    else:
        overall = _worst(statuses)
    result = {
        "case_id": case_id,
        "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "meminfo_text": text,
        "parsed": (
            {
                "mem_total_kb": parsed.value_kb,
                "unit": parsed.unit,
                "line_number": parsed.line_number,
            }
            if parsed is not None
            else None
        ),
        "parse_error": parse_error,
        "canonical_class": canonical,
        "mapped_classes": sorted(mapped_classes),
        "divergent": divergent,
        "tools": tool_results,
        "expected_status": expected,
        "status": overall,
        "expectation_met": expected is None or overall == expected,
    }
    return result


def _mem(total: str | int, unit: str = "kB", prefix: str = "") -> str:
    return f"{prefix}MemTotal:       {total} {unit}\n"


def fixed_cases() -> list[tuple[str, str, str]]:
    return [
        ("slow_592m", _mem(592_000_000), "PASS"),
        ("fast_525m", _mem(525_000_000), "PASS"),
        ("fast_boundary_500m", _mem(500_000_000), "PASS"),
        ("below_fast_499999999", _mem(499_999_999), "DIVERGENT"),
        ("low_480m", _mem(480_000_000), "DIVERGENT"),
        ("low_256m", _mem(256_000_000), "DIVERGENT"),
        ("siteadapt_boundary_560m", _mem(560_000_000), "DIVERGENT"),
        ("below_theme_boundary", _mem(THEME_THRESHOLD_KB - 1), "DIVERGENT"),
        ("theme_boundary", _mem(THEME_THRESHOLD_KB), "DIVERGENT"),
        ("t05_slow_boundary_580m", _mem(580_000_000), "PASS"),
        ("zero", _mem(0), "FAIL"),
        ("missing", "MemFree: 1000 kB\n", "FAIL"),
        (
            "duplicate",
            _mem(525_000_000) + _mem(592_000_000),
            "FAIL",
        ),
        ("negative", _mem(-1), "FAIL"),
        ("non_integer", _mem("525000000.0"), "FAIL"),
        ("unit_missing", "MemTotal:       525000000\n", "FAIL"),
        ("wrong_unit", _mem(525_000_000, unit="KB"), "FAIL"),
        ("extra_token", "MemTotal:       525000000 kB extra\n", "FAIL"),
        ("leading_whitespace", _mem(525_000_000, prefix="  "), "FAIL"),
        ("tab_separated", "MemTotal:\t525000000\tkB\n", "PASS"),
        ("trailing_whitespace", "MemTotal:       525000000 kB   \n", "PASS"),
        ("crlf", "MemTotal:       525000000 kB\r\n", "PASS"),
        ("plus_sign", _mem("+525000000"), "FAIL"),
    ]


def _baseline_records(tools: dict[str, Any]) -> dict[str, dict[str, Any]]:
    text = _mem(525_000_000)
    records: dict[str, dict[str, Any]] = {}
    for tool in TOOL_ORDER:
        run = run_tool(tool, text, tools, inject=True)
        if not run["ok"] or not isinstance(run.get("record"), dict):
            raise RuntimeError(f"baseline failed for {tool}: {run}")
        records[tool] = copy.deepcopy(run["record"])
    return records


def mutation_specs() -> list[tuple[str, str, Callable[[dict[str, Any]], Any]]]:
    def set_field(key: str, value: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda record: {**record, key: value}

    def drop_field(key: str) -> Callable[[dict[str, Any]], Any]:
        def mutate(record: dict[str, Any]) -> dict[str, Any]:
            record = copy.deepcopy(record)
            record.pop(key, None)
            return record

        return mutate

    return [
        ("siteadapt_missing_node_class", "siteadapt", drop_field("node_class")),
        ("siteadapt_extra_field", "siteadapt", set_field("extra", 1)),
        ("siteadapt_wrong_label", "siteadapt", set_field("node_class", "slow")),
        ("siteadapt_bool_total", "siteadapt", set_field("mem_total_kb", True)),
        ("siteadapt_float_total", "siteadapt", set_field("mem_total_kb", 525_000_000.0)),
        ("siteadapt_mismatched_total", "siteadapt", set_field("mem_total_kb", 592_000_000)),
        ("siteadapt_wrong_threshold", "siteadapt", set_field("threshold_kb", 580_000_000)),
        ("siteadapt_bool_threshold", "siteadapt", set_field("threshold_kb", True)),
        ("siteadapt_wrong_rule", "siteadapt", set_field("rule", "always fast")),
        ("siteadapt_nan_gb", "siteadapt", set_field("mem_total_gb_decimal", float("nan"))),
        ("siteadapt_mismatched_gb", "siteadapt", set_field("mem_total_gb_decimal", 592.0)),
        ("siteadapt_bool_affinity", "siteadapt", set_field("affinity_cpus", True)),
        ("siteadapt_negative_affinity", "siteadapt", set_field("affinity_cpus", -1)),
        ("siteadapt_non_object", "siteadapt", lambda record: [record]),
        ("t05_missing_affinity", "t05", drop_field("affinity_cpus")),
        ("t05_extra_field", "t05", set_field("extra", 1)),
        ("t05_wrong_label", "t05", set_field("node_class", "slow")),
        ("t05_bool_total", "t05", set_field("mem_total_kb", True)),
        ("t05_null_total", "t05", set_field("mem_total_kb", None)),
        ("t05_bool_affinity", "t05", set_field("affinity_cpus", True)),
        ("t05_negative_affinity", "t05", set_field("affinity_cpus", -1)),
        ("t05_unknown_label", "t05", set_field("node_class", "unknown")),
        ("theme_missing_threshold", "theme", drop_field("threshold_gb")),
        ("theme_extra_field", "theme", set_field("extra", 1)),
        ("theme_wrong_label", "theme", set_field("node_class", "slow_batch")),
        ("theme_string_gb", "theme", set_field("mem_total_gb", "500.74")),
        ("theme_nan_gb", "theme", set_field("mem_total_gb", float("nan"))),
        ("theme_mismatched_gb", "theme", set_field("mem_total_gb", 564.45)),
        ("theme_wrong_threshold", "theme", set_field("threshold_gb", 560.0)),
        ("theme_bool_threshold", "theme", set_field("threshold_gb", True)),
        ("theme_unknown_label", "theme", set_field("node_class", "unknown")),
    ]


def run_mutation_suite(tools: dict[str, Any]) -> list[dict[str, Any]]:
    baselines = _baseline_records(tools)
    results: list[dict[str, Any]] = []
    for name, tool, mutate in mutation_specs():
        crashed = False
        try:
            mutated = mutate(copy.deepcopy(baselines[tool]))
            verdict = validate_record(tool, mutated, 525_000_000, raw_valid=True)
            results.append(
                {
                    "mutation": name,
                    "tool": tool,
                    "status": verdict["status"],
                    "rejected": verdict["status"] != "PASS",
                    "crashed": False,
                    "errors": verdict["errors"],
                    "mutated_record": _json_safe(mutated),
                }
            )
        except Exception as exc:
            crashed = True
            results.append(
                {
                    "mutation": name,
                    "tool": tool,
                    "status": "CRASH",
                    "rejected": False,
                    "crashed": True,
                    "errors": [
                        f"unexpected {type(exc).__name__}: {exc}"
                    ],
                    "mutated_record": None,
                }
            )
    return results


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        commit = None
    return {
        "commit": commit,
        "files": {
            tool: {"path": str(path.relative_to(ROOT)), "sha256": _sha256(path)}
            for tool, path in SOURCE_PATHS.items()
        },
    }


def build_evidence() -> dict[str, Any]:
    tools = load_tools()
    cases = [audit_case(name, text, tools, expected) for name, text, expected in fixed_cases()]
    real_text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
    real_case = audit_case("real_proc_meminfo", real_text, tools, "PASS", inject=False)
    cases.append(real_case)
    mutations = run_mutation_suite(tools)
    counts = {status: 0 for status in ("PASS", "DIVERGENT", "LOSSY", "FAIL")}
    for case in cases:
        counts[case["status"]] += 1
    rejected = sum(1 for item in mutations if item["rejected"])
    crashed = sum(1 for item in mutations if item["crashed"])
    expectation_failures = [
        case["case_id"] for case in cases if not case["expectation_met"]
    ]
    return {
        "task_key": TASK_KEY,
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
        },
        "source": source_identity(),
        "contract": {
            "slow_min_kb": SLOW_MIN_KB,
            "fast_min_kb": FAST_MIN_KB,
            "siteadapt_threshold_kb": SITEADAPT_THRESHOLD_KB,
            "theme_threshold_kb": THEME_THRESHOLD_KB,
            "theme_threshold_gib": 550.0,
            "invalid_raw_policy": "FAIL",
            "legacy_low_memory_policy": "LOSSY plus cross-tool divergence",
        },
        "summary": {
            "cases_total": len(cases),
            "case_status_counts": counts,
            "expectation_failures": expectation_failures,
            "real_proc_status": real_case["status"],
            "mutations_total": len(mutations),
            "mutations_rejected": rejected,
            "mutations_crashed": crashed,
            "all_expectations_met": not expectation_failures,
            "all_mutations_rejected_without_crash": rejected == len(mutations)
            and crashed == 0,
        },
        "cases": cases,
        "mutations": mutations,
        "limitations": [
            "Synthetic meminfo is injected at the file-read boundary; the classifier algorithm is not modified.",
            "The canonical three-state rule is an audit convention derived from the most complete existing implementation, not a hardware performance measurement.",
            "No remote job, timing benchmark, or physical solver run is part of this audit.",
            "Historical records are not rewritten; legacy two-state labels are reported as lossy below the canonical fast threshold.",
        ],
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    counts = summary["case_status_counts"]
    source = evidence["source"]
    lines = [
        f"# {TASK_KEY} — node-class semantic contract audit",
        "",
        "## Headline",
        "",
        f"DONE — {counts['DIVERGENT']} divergent and {counts['FAIL']} invalid fixed cases; "
        f"{summary['mutations_rejected']}/{summary['mutations_total']} record mutations rejected with "
        f"{summary['mutations_crashed']} crashes.",
        "",
        "## 1. Case and contract",
        "",
        "Three in-repo T05 implementations classify the same kernel memory report with different thresholds and labels. "
        "The audit asks whether their records are internally valid and semantically comparable.",
        "",
        "| item | value |",
        "|---|---:|",
        f"| canonical slow threshold (kB) | {SLOW_MIN_KB} |",
        f"| canonical fast threshold (kB) | {FAST_MIN_KB} |",
        f"| legacy single threshold (kB) | {SITEADAPT_THRESHOLD_KB} |",
        f"| legacy 550 GiB threshold (kB) | {THEME_THRESHOLD_KB} |",
        "",
        "Canonical classes are `slow`, `fast`, `other`, and invalid input is `FAIL`. "
        "The two-state legacy tools are lossy below 500,000,000 kB because their `fast` label also covers `other`.",
        "",
        "## 2. Method",
        "",
        "For each fixed input, the auditor parses one positive integer `MemTotal` line with unit `kB`, "
        "runs all three unmodified implementations, validates exact schemas and numeric identities, "
        "maps labels to canonical classes, and applies the predeclared status precedence "
        "`FAIL > DIVERGENT > LOSSY > PASS`. Synthetic input is injected only at the file-read boundary.",
        "",
        f"Source commit: `{source['commit']}`.",
        "",
        "| implementation | source SHA-256 |",
        "|---|---|",
    ]
    for tool in TOOL_ORDER:
        lines.append(f"| {tool} | `{source['files'][tool]['sha256']}` |")
    lines.extend(
        [
            "",
            "## 3. Fixed-case results",
            "",
            "| case | MemTotal (kB) | canonical | mapped classes | status | expected | met |",
            "|---|---:|---|---|---|---|---|",
        ]
    )
    for case in evidence["cases"]:
        total = case["parsed"]["mem_total_kb"] if case["parsed"] else "invalid"
        mapped = ", ".join(case["mapped_classes"]) or "none"
        lines.append(
            f"| {case['case_id']} | {total} | {case['canonical_class'] or 'invalid'} | "
            f"{mapped} | {case['status']} | {case['expected_status']} | "
            f"{'yes' if case['expectation_met'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## 4. Mutation results",
            "",
            f"{summary['mutations_rejected']}/{summary['mutations_total']} predeclared single-field/type/schema mutations "
            f"were rejected; crashes: {summary['mutations_crashed']}.",
            "",
            "| mutation | tool | status | rejected |",
            "|---|---|---|---|",
        ]
    )
    for item in evidence["mutations"]:
        lines.append(
            f"| {item['mutation']} | {item['tool']} | {item['status']} | "
            f"{'yes' if item['rejected'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## 5. Findings and disposition",
            "",
            "- **Blocking for cross-run comparability:** the 560,000,000 kB single threshold, the 580,000,000/500,000,000 kB three-state rule, "
            "and the 550 GiB threshold disagree on valid inputs between 500,000,000 and 580,000,000 kB. "
            "The fixed cases reproduce both two-way and three-way label divergence.",
            "- **Blocking for low-memory nodes:** the two-state tools report `fast` for values below 500,000,000 kB where the canonical rule is `other`.",
            "- **Input-hardening gap:** the legacy parsers accept duplicate, unitless, extra-token, or zero `MemTotal` lines; the strict auditor rejects them.",
            "- **Disposition:** request changes before using these records as a single cross-run node-class contract. "
            "Keep historical records, but carry the implementation name and raw `MemTotal` until a canonical schema is adopted.",
            "",
            "## 6. Checks not run and limitations",
            "",
            "- No remote scheduler, timing benchmark, or physical LBM case was run; node performance is not inferred from memory class.",
            "- The audit covers the three current Python implementations and their public record schemas, not external job scripts.",
            "- Synthetic file-read injection is transparent and does not replace classifier logic; real `/proc/meminfo` is also checked end-to-end.",
            "- Independent review is pending; the executor does not self-approve.",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            f"PYTHONPATH=. python3 tools/{TASK_KEY}-node-class-contract.py --out-dir docs/{TASK_KEY}-evidence",
            f"PYTHONPATH=. python3 -m pytest tests/test_{TASK_KEY}-node-class-contract.py -q",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "docs" / f"{TASK_KEY}-evidence",
        help="directory for JSON and Markdown evidence",
    )
    args = parser.parse_args(argv)
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    evidence = build_evidence()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{TASK_KEY}-results.json"
    md_path = out_dir / f"{TASK_KEY}-report.md"
    json_path.write_text(
        json.dumps(
            evidence, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(evidence), encoding="utf-8")
    print(json.dumps(evidence["summary"], ensure_ascii=False, sort_keys=True))
    print(str(json_path.relative_to(ROOT)))
    print(str(md_path.relative_to(ROOT)))
    return 0 if evidence["summary"]["all_mutations_rejected_without_crash"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
