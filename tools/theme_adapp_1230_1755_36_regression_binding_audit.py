#!/usr/bin/env python3
"""Residual adversarial audit of T13 regression evidence binding.

The prior strict gate validates a candidate report in isolation. This audit
recomputes the complete regression block from the candidate and baseline raw
report medians, pins the declared threshold, and can pin both canonical artifact
hashes. It deliberately does not call the benchmark's comparison routine.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_SCRIPT = ROOT / "tools" / "theme_adapp_1229_2322_05_mrt_cumulant_micro.py"
PRIOR_AUDIT_SCRIPT = ROOT / "tools" / "theme_adapp_1230_0126_68_micro_audit.py"
CANDIDATE_REPORT = (
    ROOT
    / "docs"
    / "theme_adapp_1229_2322_05"
    / "theme_adapp_1229_2322_05_regression.json"
)
BASELINE_REPORT = (
    ROOT
    / "docs"
    / "theme_adapp_1229_2322_05"
    / "theme_adapp_1229_2322_05_results.json"
)
DEFAULT_OUT = (
    ROOT
    / "docs"
    / "theme_adapp_1230_1755_36"
    / "theme_adapp_1230_1755_36_results.json"
)
DEFAULT_MARKDOWN = DEFAULT_OUT.with_suffix(".md")

REVIEWED_COMMIT = "24b395fa37eb078a362605ab1b52ab53610d4334"
EXPECTED_BASELINE_SHA256 = "ab0e70b153d569efa257220e7146bb3ce08c1e437a350121c03320fb7dced686"
EXPECTED_CANDIDATE_SHA256 = "c4432f7f8370bbd392afcde6410a0c0720025835e3ea8ab987fbb1e364396baa"
SCHEMA_VERSION = "tensorlbm.adapp.t13.regression_binding_audit.v1"
DECLARED_MAX_REGRESSION_RATIO = 1.35
PHASES = ("forward", "backward", "total")


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ORIGINAL = _load_module(ORIGINAL_SCRIPT, "theme_adapp_1230_1755_36_original")
PRIOR = _load_module(PRIOR_AUDIT_SCRIPT, "theme_adapp_1230_1755_36_prior")
WORKLOAD_IDS = tuple(ORIGINAL.WORKLOAD_IDS)
GEMM_WORKLOAD_IDS = tuple(ORIGINAL.GEMM_WORKLOAD_IDS)
CONTROL_FOR = dict(ORIGINAL.CONTROL_FOR)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )
    if type(value) is not dict:
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    value = proc.stdout.strip()
    if proc.returncode != 0 or len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
        raise RuntimeError("could not determine the current commit")
    return value


def _attach_controls(workloads: list[dict[str, Any]]) -> None:
    by_id = {str(row["workload_id"]): row for row in workloads}
    for workload_id in GEMM_WORKLOAD_IDS:
        row = by_id[workload_id]
        control = by_id[CONTROL_FOR[workload_id]]
        item: dict[str, Any] = {"control_workload_id": CONTROL_FOR[workload_id]}
        for phase in PHASES:
            candidate_ms = float(row[f"{phase}_ms"]["median_ms"])
            control_ms = float(control[f"{phase}_ms"]["median_ms"])
            item[f"{phase}_latency_ratio"] = candidate_ms / control_ms
            item[f"{phase}_speedup"] = control_ms / candidate_ms
        row["control"] = item


def _refresh_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    correctness = report["correctness"]
    all_correctness = all(
        bool(row["negative_control_pass"])
        and all(bool(direction["pass"]) for direction in row["directions"])
        and (row["forward_pass"] is not False)
        for row in correctness
    )
    duration_within_budget = bool(
        float(summary["duration_s"]) <= float(report["config"]["max_duration_s"])
    )
    regression = report["regression"]
    regression_pass = regression is None or bool(regression["passed"])
    summary["all_correctness_passed"] = all_correctness
    summary["duration_within_budget"] = duration_within_budget
    summary["all_gates_passed"] = bool(
        duration_within_budget and all_correctness and regression_pass
    )


def _scale_timings(report: dict[str, Any], factor: float) -> None:
    if type(factor) not in (int, float) or not math.isfinite(float(factor)) or factor <= 0.0:
        raise ValueError("timing scale must be finite and positive")
    for row in report["workloads"]:
        for phase in PHASES:
            samples = [float(value) * float(factor) for value in row["samples_ms"][phase]]
            row["samples_ms"][phase] = samples
            median_ms = float(statistics.median(samples))
            row[f"{phase}_ms"] = {
                "median_ms": median_ms,
                "min_ms": float(min(samples)),
                "max_ms": float(max(samples)),
            }
            row[f"{phase}_mlups"] = float(row["cells"]) / (median_ms / 1000.0) / 1e6
        row["backward_forward_ratio"] = float(
            row["backward_ms"]["median_ms"] / row["forward_ms"]["median_ms"]
        )
    _attach_controls(report["workloads"])
    raw_total_s = sum(
        sum(float(value) for value in row["samples_ms"]["total"]) / 1000.0
        for row in report["workloads"]
    )
    report["summary"]["duration_s"] = max(
        float(report["summary"]["duration_s"]), raw_total_s * 1.01
    )
    _refresh_summary(report)


def recompute_regression(
    candidate: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Independently reconstruct the regression block from report medians."""
    compatible = (
        candidate["config"] == baseline["config"]
        and candidate["environment"] == baseline["environment"]
    )
    result: dict[str, Any] = {
        "baseline_sha256": canonical_sha256(baseline),
        "max_allowed_ratio": float(candidate["config"]["max_regression_ratio"]),
        "compatible": compatible,
        "reason": None if compatible else "baseline configuration or environment mismatch",
        "passed": False,
        "rows": [],
    }
    if not compatible:
        return result

    candidate_rows = {str(row["workload_id"]): row for row in candidate["workloads"]}
    baseline_rows = {str(row["workload_id"]): row for row in baseline["workloads"]}
    comparisons: list[dict[str, Any]] = []
    max_ratio = float(candidate["config"]["max_regression_ratio"])
    for workload_id in WORKLOAD_IDS:
        for phase in PHASES:
            baseline_ms = float(baseline_rows[workload_id][f"{phase}_ms"]["median_ms"])
            candidate_ms = float(candidate_rows[workload_id][f"{phase}_ms"]["median_ms"])
            ratio = candidate_ms / baseline_ms
            comparisons.append(
                {
                    "workload_id": workload_id,
                    "phase": phase,
                    "baseline_median_ms": baseline_ms,
                    "candidate_median_ms": candidate_ms,
                    "ratio": ratio,
                    "passed": ratio <= max_ratio,
                }
            )
    result["rows"] = comparisons
    result["passed"] = all(bool(row["passed"]) for row in comparisons)
    return result


def _set_regression(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["regression"] = recompute_regression(candidate, baseline)
    _refresh_summary(candidate)
    ORIGINAL.validate_report(candidate)


def _first_difference(actual: object, expected: object, path: str = "regression") -> str:
    if type(actual) is not type(expected):
        return f"{path}: type {type(actual).__name__} != {type(expected).__name__}"
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return f"{path}: key set mismatch"
        for key in expected:
            difference = _first_difference(actual[key], expected[key], f"{path}.{key}")
            if difference:
                return difference
        return ""
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return f"{path}: length {len(actual)} != {len(expected)}"
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            difference = _first_difference(left, right, f"{path}[{index}]")
            if difference:
                return difference
        return ""
    if _canonical_json(actual) != _canonical_json(expected):
        return f"{path}: {actual!r} != {expected!r}"
    return ""


def strict_validate(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    expected_baseline_sha256: str | None = None,
    expected_candidate_sha256: str | None = None,
    require_regression: bool = True,
) -> dict[str, Any]:
    """Validate prior evidence plus complete regression-to-source binding."""
    prior_candidate = PRIOR.strict_validate(candidate)
    PRIOR.strict_validate(baseline)
    if float(candidate["config"]["max_regression_ratio"]) != DECLARED_MAX_REGRESSION_RATIO:
        raise ValueError("declared max_regression_ratio is not pinned to 1.35")
    regression = candidate["regression"]
    if require_regression and type(regression) is not dict:
        raise ValueError("regression evidence is required")

    baseline_hash = canonical_sha256(baseline)
    candidate_hash = canonical_sha256(candidate)
    if expected_baseline_sha256 is not None and baseline_hash != expected_baseline_sha256:
        raise ValueError("baseline canonical SHA-256 does not match the pinned artifact")
    if expected_candidate_sha256 is not None and candidate_hash != expected_candidate_sha256:
        raise ValueError("candidate canonical SHA-256 does not match the pinned artifact")

    expected = recompute_regression(candidate, baseline)
    difference = _first_difference(regression, expected)
    if difference:
        raise ValueError(f"regression block is not bound to candidate/baseline: {difference}")

    return {
        "binding_passed": True,
        "performance_passed": bool(expected["passed"]),
        "compatible": bool(expected["compatible"]),
        "rows_checked": len(expected["rows"]),
        "max_allowed_ratio": float(expected["max_allowed_ratio"]),
        "baseline_sha256": baseline_hash,
        "candidate_sha256": candidate_hash,
        "prior_gate": prior_candidate,
    }


def _refresh_row_pass_flags(candidate: dict[str, Any]) -> None:
    regression = candidate["regression"]
    max_ratio = float(regression["max_allowed_ratio"])
    for row in regression["rows"]:
        row["ratio"] = float(row["candidate_median_ms"]) / float(row["baseline_median_ms"])
        row["passed"] = row["ratio"] <= max_ratio
    regression["passed"] = all(bool(row["passed"]) for row in regression["rows"])
    _refresh_summary(candidate)


def _drop_regression(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["regression"] = None
    _refresh_summary(candidate)


def _forge_baseline_hash(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["regression"]["baseline_sha256"] = "0" * 64


def _forge_baseline_median(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["regression"]["rows"][0]["baseline_median_ms"] *= 0.5
    _refresh_row_pass_flags(candidate)


def _forge_candidate_median(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["regression"]["rows"][0]["candidate_median_ms"] *= 0.5
    _refresh_row_pass_flags(candidate)


def _swap_medians(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    row = candidate["regression"]["rows"][0]
    row["baseline_median_ms"], row["candidate_median_ms"] = (
        row["candidate_median_ms"],
        row["baseline_median_ms"],
    )
    _refresh_row_pass_flags(candidate)


def _inflate_threshold(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["config"]["max_regression_ratio"] = 1e9
    candidate["regression"]["max_allowed_ratio"] = 1e9


def _false_incompatibility(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["regression"] = {
        "baseline_sha256": canonical_sha256(baseline),
        "max_allowed_ratio": DECLARED_MAX_REGRESSION_RATIO,
        "compatible": False,
        "reason": "baseline configuration or environment mismatch",
        "passed": False,
        "rows": [],
    }
    _refresh_summary(candidate)


def _reorder_rows(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["regression"]["rows"].reverse()


def _substitute_baseline(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    alternate = copy.deepcopy(baseline)
    _scale_timings(alternate, 0.5)
    ORIGINAL.validate_report(alternate)
    _set_regression(candidate, alternate)


def _coordinate_baseline_tamper(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    _scale_timings(baseline, 0.5)
    ORIGINAL.validate_report(baseline)
    _set_regression(candidate, baseline)


def _coordinate_candidate_tamper(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    _scale_timings(candidate, 0.5)
    _set_regression(candidate, baseline)


def _forge_candidate_commit(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["git_sha"] = "f" * 40


def _forge_baseline_commit(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    baseline["git_sha"] = "e" * 40
    _set_regression(candidate, baseline)


def _forge_baseline_environment(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    baseline["environment"]["python"] = "0.0"
    _set_regression(candidate, baseline)


def _forge_candidate_environment(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["environment"]["python"] = "0.0"
    _set_regression(candidate, baseline)


def _forge_candidate_config(candidate: dict[str, Any], baseline: dict[str, Any]) -> None:
    candidate["config"]["seed"] += 1
    _set_regression(candidate, baseline)


class Mutation:
    __slots__ = ("mutation_id", "description", "apply")

    def __init__(
        self,
        mutation_id: str,
        description: str,
        apply: Callable[[dict[str, Any], dict[str, Any]], None],
    ) -> None:
        self.mutation_id = mutation_id
        self.description = description
        self.apply = apply


MUTATIONS = (
    Mutation("M01_drop_regression", "drop all regression evidence", _drop_regression),
    Mutation("M02_baseline_hash", "forge the baseline canonical hash", _forge_baseline_hash),
    Mutation(
        "M03_baseline_median",
        "forge one baseline median and refresh ratio/pass",
        _forge_baseline_median,
    ),
    Mutation(
        "M04_candidate_median",
        "forge one candidate median and refresh ratio/pass",
        _forge_candidate_median,
    ),
    Mutation("M05_swap_medians", "swap baseline and candidate medians", _swap_medians),
    Mutation("M06_threshold", "inflate the declared threshold to 1e9", _inflate_threshold),
    Mutation(
        "M07_false_incompatible",
        "declare a false baseline incompatibility",
        _false_incompatibility,
    ),
    Mutation("M08_row_order", "reverse the regression row order", _reorder_rows),
    Mutation(
        "M09_substitute_baseline",
        "substitute a different valid baseline and refresh the block",
        _substitute_baseline,
    ),
    Mutation(
        "M10_baseline_tamper",
        "coordinate baseline timing tampering with a refreshed block",
        _coordinate_baseline_tamper,
    ),
    Mutation(
        "M11_candidate_tamper",
        "coordinate candidate timing tampering with a refreshed block",
        _coordinate_candidate_tamper,
    ),
    Mutation("M12_candidate_commit", "forge the candidate source commit", _forge_candidate_commit),
    Mutation(
        "M13_baseline_commit",
        "forge the baseline source commit and refresh its hash",
        _forge_baseline_commit,
    ),
    Mutation(
        "M14_baseline_environment",
        "forge the baseline environment and refresh the block",
        _forge_baseline_environment,
    ),
    Mutation(
        "M15_candidate_environment",
        "forge the candidate environment and refresh the block",
        _forge_candidate_environment,
    ),
    Mutation(
        "M16_candidate_config",
        "forge the candidate configuration and refresh the block",
        _forge_candidate_config,
    ),
)


def _roundtrip(report: dict[str, Any]) -> dict[str, Any]:
    return json.loads(_canonical_json(report))


def _control_reports(
    candidate: dict[str, Any], baseline: dict[str, Any]
) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []

    identical = copy.deepcopy(baseline)
    _set_regression(identical, baseline)
    controls.append(
        {
            "control_id": "C02_identical_baseline",
            "description": "candidate identical to its baseline",
            "candidate": identical,
            "baseline": copy.deepcopy(baseline),
            "pin_candidate": False,
        }
    )

    slowdown = copy.deepcopy(candidate)
    _scale_timings(slowdown, 2.0)
    _set_regression(slowdown, baseline)
    controls.append(
        {
            "control_id": "C03_honest_slowdown",
            "description": "honest 2x candidate slowdown with failed performance gate",
            "candidate": slowdown,
            "baseline": copy.deepcopy(baseline),
            "pin_candidate": False,
        }
    )

    speedup = copy.deepcopy(candidate)
    _scale_timings(speedup, 0.5)
    _set_regression(speedup, baseline)
    controls.append(
        {
            "control_id": "C04_honest_speedup",
            "description": "honest 0.5x candidate latency with passed performance gate",
            "candidate": speedup,
            "baseline": copy.deepcopy(baseline),
            "pin_candidate": False,
        }
    )

    incompatible = copy.deepcopy(candidate)
    incompatible["environment"]["python"] = "control-runtime"
    _set_regression(incompatible, baseline)
    controls.append(
        {
            "control_id": "C05_honest_incompatible",
            "description": "honest environment incompatibility with failed performance gate",
            "candidate": incompatible,
            "baseline": copy.deepcopy(baseline),
            "pin_candidate": False,
        }
    )

    controls.append(
        {
            "control_id": "C06_json_roundtrip",
            "description": "canonical JSON round trip",
            "candidate": _roundtrip(candidate),
            "baseline": _roundtrip(baseline),
            "pin_candidate": True,
        }
    )

    controls.append(
        {
            "control_id": "C07_key_order",
            "description": "semantically identical JSON with reordered object keys",
            "candidate": json.loads(json.dumps(candidate, sort_keys=True)),
            "baseline": json.loads(json.dumps(baseline, sort_keys=True)),
            "pin_candidate": True,
        }
    )
    return controls


def run_audit() -> dict[str, Any]:
    candidate = load_json(CANDIDATE_REPORT)
    baseline = load_json(BASELINE_REPORT)
    baseline_hash = canonical_sha256(baseline)
    candidate_hash = canonical_sha256(candidate)
    if baseline_hash != EXPECTED_BASELINE_SHA256:
        raise ValueError("archived baseline does not match the predeclared canonical hash")
    if candidate_hash != EXPECTED_CANDIDATE_SHA256:
        raise ValueError("archived candidate does not match the predeclared canonical hash")
    if candidate["git_sha"] != REVIEWED_COMMIT:
        raise ValueError("archived candidate source commit is not the reviewed commit")

    prior_canonical = PRIOR.strict_validate(candidate)
    canonical_gate = strict_validate(
        candidate,
        baseline,
        expected_baseline_sha256=EXPECTED_BASELINE_SHA256,
        expected_candidate_sha256=EXPECTED_CANDIDATE_SHA256,
    )

    mutation_rows: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        mutated_candidate = copy.deepcopy(candidate)
        mutated_baseline = copy.deepcopy(baseline)
        mutation.apply(mutated_candidate, mutated_baseline)
        try:
            PRIOR.strict_validate(mutated_candidate)
            old_accepted = True
            old_error = None
        except ValueError as exc:
            old_accepted = False
            old_error = str(exc)
        try:
            strict_validate(
                mutated_candidate,
                mutated_baseline,
                expected_baseline_sha256=EXPECTED_BASELINE_SHA256,
                expected_candidate_sha256=EXPECTED_CANDIDATE_SHA256,
            )
            new_rejected = False
            new_reason = None
        except ValueError as exc:
            new_rejected = True
            new_reason = str(exc)
        try:
            strict_validate(
                mutated_candidate,
                mutated_baseline,
                expected_baseline_sha256=EXPECTED_BASELINE_SHA256,
            )
            baseline_pinned_rejected = False
            baseline_pinned_reason = None
        except ValueError as exc:
            baseline_pinned_rejected = True
            baseline_pinned_reason = str(exc)
        mutation_rows.append(
            {
                "mutation_id": mutation.mutation_id,
                "description": mutation.description,
                "old_accepted": old_accepted,
                "old_error": old_error,
                "new_rejected": new_rejected,
                "new_rejection_reason": new_reason,
                "baseline_pinned_rejected": baseline_pinned_rejected,
                "baseline_pinned_rejection_reason": baseline_pinned_reason,
            }
        )

    control_rows: list[dict[str, Any]] = []
    for control in _control_reports(candidate, baseline):
        gate = strict_validate(
            control["candidate"],
            control["baseline"],
            expected_baseline_sha256=EXPECTED_BASELINE_SHA256,
            expected_candidate_sha256=(
                EXPECTED_CANDIDATE_SHA256 if control["pin_candidate"] else None
            ),
        )
        control_rows.append(
            {
                "control_id": control["control_id"],
                "description": control["description"],
                "binding_passed": gate["binding_passed"],
                "performance_passed": gate["performance_passed"],
                "compatible": gate["compatible"],
                "rows_checked": gate["rows_checked"],
            }
        )

    old_false_accepts = sum(bool(row["old_accepted"]) for row in mutation_rows)
    new_rejections = sum(bool(row["new_rejected"]) for row in mutation_rows)
    baseline_pinned_rejections = sum(
        bool(row["baseline_pinned_rejected"]) for row in mutation_rows
    )
    controls_passed = sum(bool(row["binding_passed"]) for row in control_rows)
    summary = {
        "mutation_count": len(MUTATIONS),
        "old_false_accepts": old_false_accepts,
        "new_rejections": new_rejections,
        "baseline_pinned_rejections": baseline_pinned_rejections,
        "control_count": len(control_rows),
        "controls_passed": controls_passed,
        "canonical_binding_passed": canonical_gate["binding_passed"],
        "canonical_performance_passed": canonical_gate["performance_passed"],
        "all_checks_passed": bool(
            old_false_accepts == len(MUTATIONS)
            and new_rejections == len(MUTATIONS)
            and controls_passed == len(control_rows)
            and canonical_gate["binding_passed"]
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "reviewed_commit": REVIEWED_COMMIT,
        "current_commit": _git_sha(),
        "candidate_report": str(CANDIDATE_REPORT.relative_to(ROOT)),
        "baseline_report": str(BASELINE_REPORT.relative_to(ROOT)),
        "candidate_file_sha256": file_sha256(CANDIDATE_REPORT),
        "baseline_file_sha256": file_sha256(BASELINE_REPORT),
        "candidate_canonical_sha256": candidate_hash,
        "baseline_canonical_sha256": baseline_hash,
        "config": candidate["config"],
        "environment": candidate["environment"],
        "prior_canonical_gate": prior_canonical,
        "canonical_gate": canonical_gate,
        "mutations": mutation_rows,
        "controls": control_rows,
        "summary": summary,
    }


def validate_audit_result(result: dict[str, Any]) -> None:
    summary = result["summary"]
    mutations = result["mutations"]
    controls = result["controls"]
    if summary["mutation_count"] != len(MUTATIONS) or len(mutations) != len(MUTATIONS):
        raise ValueError("audit mutation count is inconsistent")
    if [row["mutation_id"] for row in mutations] != [item.mutation_id for item in MUTATIONS]:
        raise ValueError("audit mutation order is inconsistent")
    if summary["old_false_accepts"] != sum(bool(row["old_accepted"]) for row in mutations):
        raise ValueError("audit old-false-accept count is inconsistent")
    if summary["new_rejections"] != sum(bool(row["new_rejected"]) for row in mutations):
        raise ValueError("audit new-rejection count is inconsistent")
    if summary["baseline_pinned_rejections"] != sum(
        bool(row["baseline_pinned_rejected"]) for row in mutations
    ):
        raise ValueError("audit baseline-pinned rejection count is inconsistent")
    if summary["control_count"] != len(controls):
        raise ValueError("audit control count is inconsistent")
    if summary["controls_passed"] != sum(bool(row["binding_passed"]) for row in controls):
        raise ValueError("audit control-pass count is inconsistent")
    expected = bool(
        summary["old_false_accepts"] == len(MUTATIONS)
        and summary["new_rejections"] == len(MUTATIONS)
        and summary["controls_passed"] == len(controls)
        and summary["canonical_binding_passed"]
    )
    if summary["all_checks_passed"] is not expected:
        raise ValueError("audit all_checks_passed is inconsistent")


def render_markdown(result: dict[str, Any]) -> str:
    validate_audit_result(result)
    summary = result["summary"]
    lines = [
        f"# {SCHEMA_VERSION}",
        "",
        "## Scope and independence",
        "",
        f"- reviewed commit: `{result['reviewed_commit']}`",
        f"- current commit: `{result['current_commit']}`",
        f"- candidate canonical SHA-256: `{result['candidate_canonical_sha256']}`",
        f"- baseline canonical SHA-256: `{result['baseline_canonical_sha256']}`",
        "- independence: the regression block is reconstructed without calling the original comparison routine; the prior strict gate is reused only as a prerequisite.",
        "",
        "## Method",
        "",
        "The cumulative gate validates both reports with the prior strict gate, pins the declared 1.35 threshold, recomputes compatibility and all 24 workload/phase rows from report medians, and compares the complete regression block exactly. Optional pinned candidate and baseline hashes bind the archived artifacts.",
        "",
        "## Results",
        "",
        f"- prior strict-gate false accepts: **{summary['old_false_accepts']}/{summary['mutation_count']}**",
        f"- cumulative-gate rejections: **{summary['new_rejections']}/{summary['mutation_count']}**",
        f"- baseline-pinned-only rejections: **{summary['baseline_pinned_rejections']}/{summary['mutation_count']}**",
        f"- legitimate controls accepted: **{summary['controls_passed']}/{summary['control_count']}**",
        f"- canonical performance gate passed: `{summary['canonical_performance_passed']}`",
        "",
        "| mutation | prior accepted | cumulative rejected | reason |",
        "|---|---:|---:|---|",
    ]
    for row in result["mutations"]:
        reason = str(row["new_rejection_reason"]).replace("|", "\\|")
        lines.append(
            f"| {row['mutation_id']} | {row['old_accepted']} | {row['new_rejected']} | {reason} |"
        )
    lines.extend(
        [
            "",
            "| control | binding passed | performance passed | compatible |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in result["controls"]:
        lines.append(
            f"| {row['control_id']} | {row['binding_passed']} | {row['performance_passed']} | {row['compatible']} |"
        )
    lines.extend(
        [
            "",
            "## Findings and disposition",
            "",
            "- **High:** the prior strict gate accepts a missing regression block, forged baseline hashes, and regression medians that are not present in either source report.",
            "- **High:** coordinated candidate or baseline timing tampering remains internally consistent and is accepted by the prior gate.",
            "- **High:** the declared regression threshold is caller-controlled and can be inflated without changing any row.",
            "- **Medium:** false incompatibility and non-canonical row order are accepted as valid evidence.",
            f"- **Identity limit:** baseline-pinned-only mode rejects {summary['baseline_pinned_rejections']}/{summary['mutation_count']} mutations; the remaining candidate-side substitutions require the candidate hash pin because they are indistinguishable from a legitimate fresh run without source identity.",
            "- **Disposition:** request changes to any consumer that treats the prior isolated-report gate as sufficient performance evidence. Use the cumulative gate with pinned baseline identity for archived claims and pin the candidate hash when auditing a fixed archived artifact.",
            "",
            "## Error judgment and limits",
            "",
            "This is an evidence-integrity audit, not a physical accuracy assessment. No experimental or production SUBOFF reference is used, so no physical error or `<3%` claim is made. The canonical performance gate passing means only that the archived candidate is within 1.35 of its archived baseline on all 24 median-latency rows.",
            "",
            "No figure is included because the artifact under review is a numeric performance-evidence graph, not a physical field; the mutation and control tables are the relevant comparison evidence.",
            "",
            "Checks not run: production-size SUBOFF grids, accelerator execution, full repository suite, and independent model-family verification.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme_adapp_1230_1755_36_regression_binding_audit.py --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="return nonzero unless every audit gate passes")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown-out", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    result = run_audit()
    validate_audit_result(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.write_text(render_markdown(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "markdown_out": str(args.markdown_out),
                "old_false_accepts": result["summary"]["old_false_accepts"],
                "new_rejections": result["summary"]["new_rejections"],
                "controls_passed": result["summary"]["controls_passed"],
                "all_checks_passed": result["summary"]["all_checks_passed"],
            }
        )
    )
    if args.check and not result["summary"]["all_checks_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
