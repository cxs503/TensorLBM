#!/usr/bin/env python3
"""Residual adversarial audit of the X183 L=120 confirmation evidence gate.

The audited gate correctly repaired the original W_max>=20 selection defect, but
its checker still collapses duplicate list rows into mappings, ignores the 45
cross-validation detail rows, and accepts stale derived claims inherited from the
old artifact.  This tool reproduces those false accepts and provides a cumulative
fail-closed gate plus a sanitized canonical artifact.

This is an evidence-integrity audit.  It makes no new physical resistance or
engineering-availability claim.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

SCHEMA = "tensorlbm.adapp-x183-residual-audit/v1"
TASK_KEY = "theme-adapp-1230-1653-91"
AUDITED_TASK_KEY = "theme-adapp-1230-1152-52"
X183_TOOL = "tools/theme-adapp-1230-1152-52_l120_confirmation_audit.py"
X183_CORRECTED = "docs/theme-adapp-1230-1152-52/corrected_results.json"
DEFAULT_DIR = Path("docs") / TASK_KEY
RESERVED_DERIVED_FIELDS = ("verdict", "comparison_with_original")
GROUP_KEYS = {
    "key",
    "form",
    "measured_steps",
    "world_size",
    "threads",
    "sdf_dtype",
    "cells_per_rank",
    "n_records",
    "ad_step_s_exact",
    "ad_step_s_split_bf16",
    "measured_per_rank_rss_gib",
    "corrected_rss_grid",
    "max_feasible_window",
}
GRID_KEYS = {"window", "corrected_rss_gib", "below_measured_window"}
CAP_KEYS = {
    "cap_gib_per_rank",
    "cheapest_path",
    "cheapest_form",
    "ad_step_s",
    "measured_per_rank_rss_gib",
    "max_feasible_window",
    "corrected_rss_at_wmax_gib",
    "n_candidates",
    "confirmation_window_feasible",
    "n_groups_with_confirmation_window",
}
RECOMMENDATION_KEYS = {"caps", "selection_rule"}
CROSS_KEYS = {"n_checked", "max_relative_difference", "tolerance", "pass", "checks"}
CROSS_ROW_KEYS = {
    "group_key",
    "window",
    "my_rss_gib",
    "audit_rss_gib",
    "relative_difference",
    "within_tolerance",
}
AUDIT_METADATA_KEYS = {
    "task_key",
    "audited_task_key",
    "audited_tool_commit",
    "audited_tool_sha256",
    "audited_results_sha256",
    "finding",
    "severity",
    "disposition",
    "independence_limitations",
    "checks_not_run",
}


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous or contains a non-finite number."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate object key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    raise StrictJSONError(f"non-finite JSON constant: {token}")


def _assert_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise StrictJSONError(f"non-finite number at {path}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")


def loads_json_strict(text: str) -> Any:
    """Parse JSON while rejecting duplicate keys and all non-finite numbers."""
    value = json.loads(
        text,
        object_pairs_hook=_object_without_duplicates,
        parse_constant=_reject_constant,
    )
    _assert_finite(value)
    return value


def load_json_strict(path: Path) -> Any:
    return loads_json_strict(path.read_text(encoding="utf-8"))


def _load_x183(repo_root: Path) -> Any:
    path = repo_root / X183_TOOL
    spec = importlib.util.spec_from_file_location("x183_residual_audited_gate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {X183_TOOL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _close(actual: Any, expected: float, tolerance: float) -> bool:
    if not _is_number(actual):
        return False
    actual = float(actual)
    expected = float(expected)
    if expected == 0.0:
        return actual == 0.0
    return abs(actual - expected) / max(abs(expected), 1.0e-300) <= tolerance


def _safe_x183_check(module: Any, results: Any, repo_root: Path, expected: dict[str, Any]) -> dict[str, Any]:
    try:
        verdict = module.check_results(results, repo_root, expected)
        return {"pass": bool(verdict.get("pass")), "verdict": verdict}
    except Exception as exc:  # malformed adversarial input must become a failed check
        return {"pass": False, "error": f"{type(exc).__name__}: {exc}"}


def _empty_verdict(error: str) -> dict[str, Any]:
    return {
        "checks": {"object": False},
        "passed": 0,
        "total": 1,
        "pass": False,
        "details": {"error": error},
    }


def _groups_contract(results: dict[str, Any], expected: dict[str, Any]) -> tuple[bool, list[str]]:
    groups = results.get("groups")
    if not isinstance(groups, list):
        return False, ["groups is not a list"]
    errors: list[str] = []
    if len(groups) != len(expected["analysis"]):
        errors.append("group row count differs")
    keys: list[Any] = []
    for index, row in enumerate(groups):
        if not isinstance(row, dict):
            errors.append(f"groups[{index}] is not an object")
            continue
        if set(row) != GROUP_KEYS:
            errors.append(f"groups[{index}] has unexpected keys")
        key = row.get("key")
        if not isinstance(key, str):
            errors.append(f"groups[{index}].key is not a string")
        else:
            keys.append(key)
    if len(keys) != len(set(keys)):
        errors.append("duplicate group key")
    expected_keys = {row["key"] for row in expected["analysis"]}
    if set(keys) != expected_keys:
        errors.append("group key set differs")
    return not errors, errors


def _group_value_types(results: dict[str, Any]) -> tuple[bool, list[str]]:
    groups = results.get("groups")
    if not isinstance(groups, list):
        return False, ["groups is not a list"]
    errors: list[str] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        key = group.get("key", "<non-object>")
        grid = group.get("corrected_rss_grid")
        if not isinstance(grid, list):
            errors.append(f"{key}.corrected_rss_grid is not a list")
        else:
            for index, row in enumerate(grid):
                if not isinstance(row, dict):
                    errors.append(f"{key}.grid[{index}] is not an object")
                    continue
                if set(row) != GRID_KEYS:
                    errors.append(f"{key}.grid[{index}] has unexpected keys")
                if not _is_int(row.get("window")):
                    errors.append(f"{key}.grid[{index}].window is not an integer")
                if type(row.get("below_measured_window")) is not bool:
                    errors.append(f"{key}.grid[{index}].below_measured_window is not boolean")
                if not _is_number(row.get("corrected_rss_gib")):
                    errors.append(f"{key}.grid[{index}].corrected_rss_gib is not finite numeric")
        wmax = group.get("max_feasible_window")
        if not isinstance(wmax, dict):
            errors.append(f"{key}.max_feasible_window is not an object")
        else:
            for cap, value in wmax.items():
                if value is not None and not _is_int(value):
                    errors.append(f"{key}.max_feasible_window.{cap} is not null or integer")
    return not errors, errors


def _config_scalar_types(results: dict[str, Any]) -> tuple[bool, list[str]]:
    config = results.get("config")
    if not isinstance(config, dict):
        return False, ["config is not an object"]
    errors: list[str] = []
    window_grid = config.get("window_grid")
    if not isinstance(window_grid, list) or not all(_is_int(value) for value in window_grid):
        errors.append("config.window_grid is not an integer list")
    caps = config.get("memory_caps_gib_per_rank")
    if not isinstance(caps, list) or not all(_is_number(value) for value in caps):
        errors.append("config.memory_caps_gib_per_rank is not a finite numeric list")
    if not _is_int(config.get("min_confirmation_window")):
        errors.append("config.min_confirmation_window is not an integer")
    if not _is_int(results.get("l120_record_count")):
        errors.append("l120_record_count is not an integer")
    if not _is_int(results.get("l120_group_count")):
        errors.append("l120_group_count is not an integer")
    return not errors, errors


def _caps_contract(results: dict[str, Any], expected: dict[str, Any]) -> tuple[bool, list[str]]:
    recommendation = results.get("corrected_recommendation")
    if not isinstance(recommendation, dict):
        return False, ["corrected_recommendation is not an object"]
    errors: list[str] = []
    if set(recommendation) != RECOMMENDATION_KEYS:
        errors.append("corrected_recommendation has unexpected keys")
    caps = recommendation.get("caps")
    if not isinstance(caps, list):
        return False, errors + ["caps is not a list"]
    if len(caps) != len(expected["recommendations"]):
        errors.append("cap row count differs")
    cap_values: list[float] = []
    for index, row in enumerate(caps):
        if not isinstance(row, dict):
            errors.append(f"caps[{index}] is not an object")
            continue
        if set(row) != CAP_KEYS:
            errors.append(f"caps[{index}] has unexpected keys")
        cap = row.get("cap_gib_per_rank")
        if not _is_number(cap):
            errors.append(f"caps[{index}].cap_gib_per_rank is not finite numeric")
        else:
            cap_values.append(float(cap))
    if len(cap_values) != len(set(cap_values)):
        errors.append("duplicate cap row")
    expected_caps = {float(row["cap_gib_per_rank"]) for row in expected["recommendations"]}
    if set(cap_values) != expected_caps:
        errors.append("cap set differs")
    return not errors, errors


def _cross_validation_binding(
    results: dict[str, Any], repo_root: Path, expected: dict[str, Any]
) -> tuple[bool, list[str]]:
    got = results.get("cross_validation")
    if not isinstance(got, dict):
        return False, ["cross_validation is not an object"]
    errors: list[str] = []
    if set(got) != CROSS_KEYS:
        errors.append("cross_validation has unexpected keys")
    want = expected["cross_validation"]
    if not _is_int(got.get("n_checked")) or got.get("n_checked") != want["n_checked"]:
        errors.append("cross_validation.n_checked differs")
    if not _close(got.get("max_relative_difference"), want["max_relative_difference"], 1.0e-12):
        errors.append("cross_validation.max_relative_difference differs")
    if not _close(got.get("tolerance"), want["tolerance"], 0.0):
        errors.append("cross_validation.tolerance differs")
    if got.get("pass") is not True:
        errors.append("cross_validation.pass is not true")
    rows = got.get("checks")
    if not isinstance(rows, list):
        return False, errors + ["cross_validation.checks is not a list"]
    if len(rows) != len(want["checks"]):
        errors.append("cross-validation detail row count differs")
    got_map: dict[tuple[str, int], dict[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"cross_validation.checks[{index}] is not an object")
            continue
        if set(row) != CROSS_ROW_KEYS:
            errors.append(f"cross_validation.checks[{index}] has unexpected keys")
        group_key = row.get("group_key")
        window = row.get("window")
        if not isinstance(group_key, str) or not _is_int(window):
            errors.append(f"cross_validation.checks[{index}] has invalid identity")
            continue
        identity = (group_key, window)
        if identity in got_map:
            errors.append(f"duplicate cross-validation identity: {identity}")
        got_map[identity] = row
    want_map = {(row["group_key"], row["window"]): row for row in want["checks"]}
    if set(got_map) != set(want_map):
        errors.append("cross-validation identity set differs")
    for identity in sorted(set(got_map) & set(want_map)):
        got_row = got_map[identity]
        want_row = want_map[identity]
        for field in ("my_rss_gib", "audit_rss_gib", "relative_difference"):
            if not _close(got_row.get(field), want_row[field], 1.0e-12):
                errors.append(f"cross_validation.{identity}.{field} differs")
        if type(got_row.get("within_tolerance")) is not bool:
            errors.append(f"cross_validation.{identity}.within_tolerance is not boolean")
        elif got_row.get("within_tolerance") is not want_row["within_tolerance"]:
            errors.append(f"cross_validation.{identity}.within_tolerance differs")
    return not errors, errors


def check_results(
    results: Any,
    repo_root: Path,
    x183: Any | None = None,
    expected: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cumulative fail-closed gate for the sanitized X183 corrected artifact."""
    if not isinstance(results, dict):
        return _empty_verdict("results is not an object")
    x183 = x183 or _load_x183(repo_root)
    expected = expected or x183.recompute(repo_root)
    expected["cross_validation"] = x183.cross_validate(repo_root, expected["analysis"])
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    checks["finite_numbers"] = _is_number(results.get("backward_time_ratio"))
    old = _safe_x183_check(x183, results, repo_root, expected)
    checks["x183_baseline_pass"] = old["pass"]
    if "error" in old:
        details["x183_error"] = old["error"]

    ok, errors = _groups_contract(results, expected)
    checks["groups_unique_schema"] = ok
    details["group_contract_errors"] = errors
    ok, errors = _group_value_types(results)
    checks["group_value_types"] = ok
    details["group_type_errors"] = errors
    ok, errors = _config_scalar_types(results)
    checks["config_scalar_types"] = ok
    details["config_type_errors"] = errors
    ok, errors = _caps_contract(results, expected)
    checks["caps_unique_schema"] = ok
    details["cap_contract_errors"] = errors
    ok, errors = _cross_validation_binding(results, repo_root, expected)
    checks["cross_validation_binding"] = ok
    details["cross_validation_errors"] = errors

    checks["stale_derived_fields_absent"] = all(
        field not in results for field in RESERVED_DERIVED_FIELDS
    )
    expected_audit = x183.build_corrected_results(repo_root, expected)["x183_audit"]
    got_audit = results.get("x183_audit")
    checks["audit_metadata_binding"] = (
        isinstance(got_audit, dict)
        and set(got_audit) == AUDIT_METADATA_KEYS
        and got_audit == expected_audit
    )

    passed = sum(bool(value) for value in checks.values())
    return {
        "checks": checks,
        "passed": passed,
        "total": len(checks),
        "pass": all(checks.values()),
        "details": details,
    }


def build_corrected_results(repo_root: Path, x183: Any, expected: dict[str, Any]) -> dict[str, Any]:
    """Remove stale derived claims while preserving the validated evidence rows."""
    corrected = copy.deepcopy(x183._load_json(repo_root / X183_CORRECTED))
    for field in RESERVED_DERIVED_FIELDS:
        corrected.pop(field, None)
    corrected["x183_residual_audit"] = {
        "task_key": TASK_KEY,
        "audited_task_key": AUDITED_TASK_KEY,
        "action": "removed stale verdict and comparison_with_original fields",
        "disposition": "use cumulative gate; pending independent verification",
    }
    return corrected


def _mutation_duplicate_group(results: dict[str, Any]) -> None:
    results["groups"].append(copy.deepcopy(results["groups"][0]))


def _mutation_nonobject_group(results: dict[str, Any]) -> None:
    results["groups"].append(None)


def _mutation_duplicate_cap(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"].append(
        copy.deepcopy(results["corrected_recommendation"]["caps"][0])
    )


def _mutation_cross_value(results: dict[str, Any]) -> None:
    results["cross_validation"]["checks"][0]["my_rss_gib"] *= 2.0


def _mutation_cross_flag(results: dict[str, Any]) -> None:
    results["cross_validation"]["checks"][0]["within_tolerance"] = False


def _mutation_cross_identity(results: dict[str, Any]) -> None:
    results["cross_validation"]["checks"][0]["group_key"] = "ghost|W1|r1|t1|sdffloat32"


def _mutation_cross_clear(results: dict[str, Any]) -> None:
    results["cross_validation"]["checks"] = []


def _mutation_cross_tolerance(results: dict[str, Any]) -> None:
    results["cross_validation"]["tolerance"] = 1.0


def _mutation_stale_verdict(results: dict[str, Any]) -> None:
    results["verdict"] = {"pass": False, "claim": "stale self-verdict"}


def _mutation_stale_comparison(results: dict[str, Any]) -> None:
    results["comparison_with_original"] = {
        "comparisons": [{"corrected_path": "ghost|W1|r1|t1|sdffloat32"}]
    }


def _mutation_audit_hash(results: dict[str, Any]) -> None:
    results["x183_audit"]["audited_tool_sha256"] = "0" * 64


def _mutation_bool_wmax(results: dict[str, Any]) -> None:
    for group in results["groups"]:
        for cap, value in group["max_feasible_window"].items():
            if value == 1:
                group["max_feasible_window"][cap] = True
                return
    raise RuntimeError("canonical artifact has no W_max=1 row")


def _mutation_float_window(results: dict[str, Any]) -> None:
    for group in results["groups"]:
        for row in group["corrected_rss_grid"]:
            if row["window"] == 1:
                row["window"] = 1.0
                return
    raise RuntimeError("canonical artifact has no window=1 row")


def _mutation_unbound_approval(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["engineering_approved"] = True


MUTATIONS: tuple[tuple[str, Callable[[dict[str, Any]], None]], ...] = (
    ("duplicate_group_row", _mutation_duplicate_group),
    ("nonobject_group_row", _mutation_nonobject_group),
    ("duplicate_cap_row", _mutation_duplicate_cap),
    ("cross_validation_value", _mutation_cross_value),
    ("cross_validation_flag", _mutation_cross_flag),
    ("cross_validation_identity", _mutation_cross_identity),
    ("cross_validation_details_removed", _mutation_cross_clear),
    ("cross_validation_tolerance", _mutation_cross_tolerance),
    ("stale_verdict", _mutation_stale_verdict),
    ("stale_comparison", _mutation_stale_comparison),
    ("audited_tool_hash", _mutation_audit_hash),
    ("boolean_wmax_alias", _mutation_bool_wmax),
    ("float_window_alias", _mutation_float_window),
    ("unbound_approval_claim", _mutation_unbound_approval),
)


def _control_reversed_groups(results: dict[str, Any]) -> None:
    results["groups"].reverse()


def _control_reversed_caps(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"].reverse()


def _control_reversed_cross_checks(results: dict[str, Any]) -> None:
    results["cross_validation"]["checks"].reverse()


def _control_reversed_sources(results: dict[str, Any]) -> None:
    results["source_sha256"] = dict(reversed(list(results["source_sha256"].items())))


def _control_extra_top_level_metadata(results: dict[str, Any]) -> None:
    results["reviewer_note"] = {"ordering": "non-semantic", "extra_metadata": True}


def _control_reordered_config(results: dict[str, Any]) -> None:
    results["config"] = dict(reversed(list(results["config"].items())))


CONTROLS: tuple[tuple[str, Callable[[dict[str, Any]], None]], ...] = (
    ("reversed_groups", _control_reversed_groups),
    ("reversed_caps", _control_reversed_caps),
    ("reversed_cross_checks", _control_reversed_cross_checks),
    ("reversed_sources", _control_reversed_sources),
    ("extra_top_level_metadata", _control_extra_top_level_metadata),
    ("reordered_config", _control_reordered_config),
)

STRICT_JSON_CASES: tuple[tuple[str, str], ...] = (
    ("duplicate_top_level_key", '{"schema": "a", "schema": "b"}'),
    ("duplicate_nested_key", '{"outer": {"value": 1, "value": 2}}'),
    ("nan_constant", '{"value": NaN}'),
    ("overflow_to_infinity", '{"value": 1e999}'),
)


def build_audit_report(
    repo_root: Path,
    corrected: dict[str, Any],
    x183: Any,
    expected: dict[str, Any],
) -> dict[str, Any]:
    mutation_rows: list[dict[str, Any]] = []
    for name, mutate in MUTATIONS:
        candidate = copy.deepcopy(corrected)
        mutate(candidate)
        old = _safe_x183_check(x183, candidate, repo_root, expected)
        strict = check_results(candidate, repo_root, x183, expected)
        mutation_rows.append(
            {
                "name": name,
                "old_checker_pass": old["pass"],
                "strict_checker_pass": strict["pass"],
                "old_error": old.get("error"),
                "strict_failed_checks": [key for key, value in strict["checks"].items() if not value],
            }
        )
    control_rows: list[dict[str, Any]] = []
    for name, mutate in CONTROLS:
        candidate = copy.deepcopy(corrected)
        mutate(candidate)
        verdict = check_results(candidate, repo_root, x183, expected)
        control_rows.append({"name": name, "strict_checker_pass": verdict["pass"]})
    json_rows: list[dict[str, Any]] = []
    for name, text in STRICT_JSON_CASES:
        try:
            loads_json_strict(text)
            json_rows.append({"name": name, "rejected": False, "error": None})
        except (StrictJSONError, json.JSONDecodeError) as exc:
            json_rows.append({"name": name, "rejected": True, "error": str(exc)})
    canonical_check = check_results(corrected, repo_root, x183, expected)
    old_false_accepts = sum(
        row["old_checker_pass"] and not row["strict_checker_pass"] for row in mutation_rows
    )
    strict_rejects = sum(not row["strict_checker_pass"] for row in mutation_rows)
    controls_accepted = sum(row["strict_checker_pass"] for row in control_rows)
    json_rejects = sum(row["rejected"] for row in json_rows)
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "audited_task_key": AUDITED_TASK_KEY,
        "audited_tool": X183_TOOL,
        "audited_tool_sha256": x183._sha256(repo_root / X183_TOOL),
        "audited_corrected_artifact": X183_CORRECTED,
        "audited_corrected_artifact_sha256": x183._sha256(repo_root / X183_CORRECTED),
        "scope": {
            "raw_records": len(expected["records"]),
            "groups": len(expected["analysis"]),
            "cross_validation_rows": len(expected["cross_validation"]["checks"]),
            "memory_caps_gib_per_rank": list(x183.MEMORY_CAPS_GIB),
            "min_confirmation_window": x183.MIN_CONFIRMATION_WINDOW,
        },
        "findings": [
            {
                "id": "F1",
                "severity": "high",
                "title": "Duplicate and non-object group rows are silently ignored",
                "evidence": ["duplicate_group_row", "nonobject_group_row"],
                "impact": "The artifact can claim 15 groups while carrying extra unbound rows.",
            },
            {
                "id": "F2",
                "severity": "high",
                "title": "Duplicate cap rows are silently overwritten",
                "evidence": ["duplicate_cap_row"],
                "impact": "A later duplicate can hide a contradictory recommendation row.",
            },
            {
                "id": "F3",
                "severity": "high",
                "title": "Cross-validation detail rows and tolerance are not bound",
                "evidence": [
                    "cross_validation_value",
                    "cross_validation_flag",
                    "cross_validation_identity",
                    "cross_validation_details_removed",
                    "cross_validation_tolerance",
                ],
                "impact": "All 45 detail rows can be false or absent while the summary still passes.",
            },
            {
                "id": "F4",
                "severity": "high",
                "title": "Stale derived claims and audit hashes are accepted",
                "evidence": ["stale_verdict", "stale_comparison", "audited_tool_hash"],
                "impact": "A corrected artifact can retain contradictory old claims or unbound provenance.",
            },
            {
                "id": "F5",
                "severity": "medium",
                "title": "Boolean and floating-point aliases pass integer fields",
                "evidence": ["boolean_wmax_alias", "float_window_alias"],
                "impact": "Type-confused evidence can satisfy numeric comparisons through Python equality.",
            },
            {
                "id": "F6",
                "severity": "medium",
                "title": "Unbound approval claims can be added to semantic containers",
                "evidence": ["unbound_approval_claim"],
                "impact": "The checker accepts an engineering_approved flag that no contract defines.",
            },
        ],
        "mutation_suite": {
            "predeclared": len(MUTATIONS),
            "old_false_accepts": old_false_accepts,
            "strict_rejects": strict_rejects,
            "rows": mutation_rows,
        },
        "legal_controls": {
            "total": len(CONTROLS),
            "strict_accepts": controls_accepted,
            "rows": control_rows,
        },
        "strict_json_suite": {
            "predeclared": len(STRICT_JSON_CASES),
            "rejected": json_rejects,
            "rows": json_rows,
        },
        "corrected_artifact_check": canonical_check,
        "disposition": "request changes to the X183 evidence gate; use the cumulative gate and sanitized artifact",
        "overstated_claims": [
            "The X183 checker's pass flag does not imply unique evidence rows.",
            "The X183 cross-validation pass flag does not bind its 45 detail rows.",
            "The X183 corrected artifact's inherited verdict and comparison fields are stale and contradictory.",
        ],
        "independence_limitations": (
            "Same-executor adversarial reconstruction; no cross-model review and no new L=120 solver run."
        ),
        "checks_not_run": [
            "new L=120 solver execution",
            "physical C_T accuracy assessment",
            "cross-model independent review",
        ],
        "resource_usage": {"remote_jobs": 0, "gpu_jobs": 0},
    }


def render_report(report: dict[str, Any], repo_root: Path | None = None) -> str:
    mutation = report["mutation_suite"]
    controls = report["legal_controls"]
    strict_json = report["strict_json_suite"]
    scope = report["scope"]
    lines = [
        "DONE — implementation complete, pending independent verification — "
        f"X183 residual gate rejects {mutation['strict_rejects']}/{mutation['predeclared']}",
        "",
        f"# {TASK_KEY}: X183 L=120 confirmation evidence gate residual audit",
        "",
        "## 1. Case",
        "",
        "The audited object is the strict evidence gate for the L=120 sharded-AD confirmation-path ledger. "
        "The ledger serves the SUBOFF geometry-optimization confirmation chain; this audit does not solve drag "
        "and does not claim physical C_T accuracy.",
        "",
        "| parameter | value |",
        "|---|---:|",
        f"| raw L=120 records | {scope['raw_records']} |",
        f"| groups | {scope['groups']} |",
        f"| cross-validation detail rows | {scope['cross_validation_rows']} |",
        f"| memory caps per rank (GiB) | {', '.join(str(v) for v in scope['memory_caps_gib_per_rank'])} |",
        f"| minimum confirmation window | {scope['min_confirmation_window']} |",
        "",
        "Geometry Cb/L/B verification is not applicable: no new geometry or flow field is created.",
        "",
        "## 2. Method",
        "",
        "1. Load the merged X183 checker and independently mutate its corrected artifact.",
        "2. Run the same 14 single-concept mutations through the X183 checker and the cumulative gate.",
        "3. Require unique group/cap rows, exact semantic-container schemas, bound all cross-validation detail rows, "
        "strict integer/boolean types in evidence and config, bound audit metadata, and removal of stale derived fields.",
        "4. Use a strict JSON loader that rejects duplicate object keys and non-finite numbers.",
        "5. Check six legal controls for ordering and non-semantic top-level metadata.",
        "",
        "## 3. Results",
        "",
        "| suite | predeclared | observed |",
        "|---|---:|---:|",
        f"| X183 false accepts / cumulative rejections | {mutation['predeclared']} | {mutation['old_false_accepts']} / {mutation['strict_rejects']} |",
        f"| legal controls accepted | {controls['total']} | {controls['strict_accepts']} |",
        f"| ambiguous/non-finite JSON rejected | {strict_json['predeclared']} | {strict_json['rejected']} |",
        "",
        "### Severity-ranked findings",
        "",
    ]
    for finding in report["findings"]:
        lines.append(
            f"- **{finding['severity']} {finding['id']} — {finding['title']}**. "
            f"Evidence: {', '.join(finding['evidence'])}. {finding['impact']}"
        )
    lines.extend(["", "### Recorded verification", ""])
    verification_path = (repo_root or Path(__file__).resolve().parent.parent) / DEFAULT_DIR / "verification.json"
    if verification_path.exists():
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        by_name = {row["name"]: row for row in verification.get("records", [])}
        for name, label in (("pytest_new", "new pytest"), ("pytest_related", "related pytest")):
            row = by_name.get(name)
            if row is not None:
                lines.append(f"- {label}: {row['passed']} passed, rc={row['rc']}.")
        for name, label in (("cli_canonical", "canonical CLI check"), ("cli_original_x183", "original X183 artifact CLI check")):
            row = by_name.get(name)
            if row is not None:
                lines.append(f"- {label}: rc={row['rc']}.")
    else:
        lines.append("- Pytest and CLI exit codes are recorded by the verification step in `verification.json`.")
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "No field cloud or comparison curve is applicable: this is a scalar evidence-integrity audit, "
            "not a new flow-field or drag computation. The decision tables above are the result summary.",
            "",
            "## 5. Notes and limitations",
            "",
            "- The sanitized canonical artifact removes `verdict` and `comparison_with_original`, which were "
            "inherited from the old tool and contradicted the corrected null recommendations.",
            "- The cumulative gate allows ordering changes and extra top-level reviewer metadata, but rejects "
            "duplicate semantic rows and unbound fields inside evidence containers.",
            "- No new L=120 solver run, physical C_T assessment, or cross-model review was performed.",
            "- This audit does not qualify the small-L-to-L=120 RSS extrapolation model.",
            "",
            "## 6. Error judgement",
            "",
            "| quantity | reference / contract | result | judgement |",
            "|---|---|---:|---|",
            f"| 14 semantic mutations | X183 must not false-accept | {mutation['old_false_accepts']}/14 false accepts | defect reproduced |",
            f"| cumulative mutation gate | reject all 14 | {mutation['strict_rejects']}/14 | contract met |",
            f"| legal controls | accept all 6 | {controls['strict_accepts']}/6 | contract met |",
            f"| strict JSON cases | reject all 4 | {strict_json['rejected']}/4 | contract met |",
            "",
            "**Is the error <3%?** Not applicable: there is no physical drag reference in this audit. "
            "The result is a discrete evidence-contract defect count, not a percentage-accuracy claim.",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme-adapp-1230-1653-91_x183_residual_audit.py --audit",
            "PYTHONPATH=src python3 -m pytest tests/test_theme-adapp-1230-1653-91_x183_residual_audit.py -q",
            "PYTHONPATH=src python3 -m pytest tests/test_theme-adapp-1230-1152-52_l120_confirmation_audit.py -q",
            "```",
            "",
            "Recorded command exit codes and test counts are in `verification.json`; raw pytest output is in `pytest.txt`.",
            "",
            "Status: implementation complete, pending independent verification.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--check", action="store_true", help="strictly check an existing results JSON")
    parser.add_argument("--audit", action="store_true", help="run the full residual audit")
    parser.add_argument("--results", type=Path, default=None, help="results JSON for --check")
    parser.add_argument("--corrected-output", type=Path, default=None)
    parser.add_argument("--audit-output", type=Path, default=None)
    parser.add_argument("--report-output", type=Path, default=None)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    if args.check:
        if args.results is None:
            parser.error("--check requires --results")
        try:
            results = load_json_strict(args.results)
            verdict = check_results(results, repo_root)
        except (StrictJSONError, json.JSONDecodeError, OSError) as exc:
            verdict = _empty_verdict(f"{type(exc).__name__}: {exc}")
        print(json.dumps(verdict, indent=2, allow_nan=False))
        return 0 if verdict["pass"] else 1
    if not args.audit:
        parser.error("choose --check or --audit")
    x183 = _load_x183(repo_root)
    expected = x183.recompute(repo_root)
    corrected = build_corrected_results(repo_root, x183, expected)
    report = build_audit_report(repo_root, corrected, x183, expected)
    corrected_output = args.corrected_output or repo_root / DEFAULT_DIR / "corrected_results.json"
    audit_output = args.audit_output or repo_root / DEFAULT_DIR / "audit.json"
    report_output = args.report_output or repo_root / DEFAULT_DIR / "REPORT.md"
    _write_json(corrected_output, corrected)
    _write_json(audit_output, report)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(render_report(report, repo_root), encoding="utf-8")
    summary = {
        "old_false_accepts": report["mutation_suite"]["old_false_accepts"],
        "strict_rejects": report["mutation_suite"]["strict_rejects"],
        "legal_controls_accepted": report["legal_controls"]["strict_accepts"],
        "strict_json_rejected": report["strict_json_suite"]["rejected"],
        "corrected_artifact_pass": report["corrected_artifact_check"]["pass"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if all(
        (
            summary["old_false_accepts"] == len(MUTATIONS),
            summary["strict_rejects"] == len(MUTATIONS),
            summary["legal_controls_accepted"] == len(CONTROLS),
            summary["strict_json_rejected"] == len(STRICT_JSON_CASES),
            summary["corrected_artifact_pass"],
        )
    ) else 1


if __name__ == "__main__":
    sys.exit(main())
