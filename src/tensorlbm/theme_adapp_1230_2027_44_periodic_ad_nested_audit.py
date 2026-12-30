"""Residual nested-contract audit for the periodic sharded AD evidence gate.

The preceding cumulative gate binds rank records, gradients, commands, and
archived findings, but Python equality still admits boolean/integer/float
substitution in several nested fields.  It also admits tiny negative error
values and an unbounded elapsed-time field.  This module runs the real
preceding collector, applies twelve predeclared residual mutations, and
provides a cumulative gate with exact nested types and semantic bounds.

This is an evidence-contract audit, not a physical-accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from . import theme_adapp_1230_1713_09_periodic_ad_residual_audit as legacy

__all__ = [
    "EXPECTED_THRESHOLDS",
    "FINDING_REASON_CODES",
    "LEGAL_CONTROLS",
    "MAX_ELAPSED_S",
    "MUTATIONS",
    "NONNEGATIVE_METRIC_KEYS",
    "SCHEMA",
    "apply_mutation",
    "collect_evidence",
    "render_report",
    "strict_bundle_gate",
    "strict_case_gate",
]

TASK_KEY = "theme-adapp-1230-2027-44"
SCHEMA = "periodic-sharded-ad-nested-contract-audit/v1"
AUDIT_MODULE = "tensorlbm.theme_adapp_1230_2027_44_periodic_ad_nested_audit"
AUDIT_PATH = "src/tensorlbm/theme_adapp_1230_2027_44_periodic_ad_nested_audit.py"
REPO = Path(__file__).resolve().parents[2]
TARGET_SUBJECT_PATHS = legacy.SUBJECT_PATHS
TARGET_CASE_SUBJECT_PATHS = legacy.legacy.SUBJECT_PATHS
SUBJECT_PATHS = TARGET_SUBJECT_PATHS + (AUDIT_PATH,)
MAX_ELAPSED_S = 120.0
EXPECTED_THRESHOLDS = dict(legacy.EXPECTED_THRESHOLDS)
LEGAL_CONTROLS = legacy.LEGAL_CONTROLS
CONTROL_BY_NAME = {item[0]: item[1:] for item in LEGAL_CONTROLS}
NONNEGATIVE_METRIC_KEYS = (
    "distributed_final_rel_error",
    "distributed_grad_f0_rel_error",
    "distributed_grad_tau_rel_error",
    "distributed_loss_rel_error",
    "distributed_loss_spread",
    "naive_local_roll_rel_error",
    "direction_rel_error",
    "tau_rel_error",
)
COUNT_KEYS = (
    "n_controls",
    "n_controls_accepted",
    "n_mutations",
    "n_naive_false_accepts",
    "n_strict_rejections",
)
TARGET_COUNT_KEYS = COUNT_KEYS
PREDECLARED_TARGET_KEYS = (
    "naive_false_accept_target",
    "strict_reject_target",
    "legal_accept_target",
)
SUMMARY_KEYS = set(COUNT_KEYS) | {"max_recompute_abs_error"}
BUNDLE_KEYS = {
    "schema",
    "audited_module",
    "target_module",
    "source_commit",
    "subject_sha256",
    "target",
    "predeclared",
    "legal_results",
    "findings",
    "summary",
    "passed",
}
PREDECLARED_KEYS = {
    "legal_controls",
    "invalid_variants",
    "thresholds",
    "metric_abs_tol",
    "max_elapsed_s",
    "naive_false_accept_target",
    "strict_reject_target",
    "legal_accept_target",
}
FINDING_KEYS = {"naive_accepted", "strict_accepted", "reasons"}

MUTATIONS = (
    "summary_extra_key",
    "summary_float_counts",
    "predeclared_float_targets",
    "summary_max_negative_tiny",
    "checks_int",
    "legal_results_int",
    "elapsed_huge",
    "metric_negative_tiny",
    "loss_spread_negative_tiny",
    "recompute_max_negative_tiny",
    "residual_max_negative_tiny",
    "residual_abs_negative_tiny",
)
CASE_MUTATION_NAMES = {
    "checks_int",
    "elapsed_huge",
    "metric_negative_tiny",
    "loss_spread_negative_tiny",
    "recompute_max_negative_tiny",
    "residual_max_negative_tiny",
    "residual_abs_negative_tiny",
}
FINDING_REASON_CODES: dict[str, list[str]] = {
    "summary_extra_key": ["target_summary_keys_mismatch"],
    "summary_float_counts": ["target_summary_count_type"],
    "predeclared_float_targets": ["target_predeclared_target_type"],
    "summary_max_negative_tiny": ["target_summary_max_error_negative"],
    "checks_int": ["control_canonical_w2:checks_not_boolean"],
    "legal_results_int": ["target_legal_result_not_boolean"],
    "elapsed_huge": ["control_canonical_w2:elapsed_above_limit"],
    "metric_negative_tiny": [
        "control_canonical_w2:negative_metric:distributed_final_rel_error"
    ],
    "loss_spread_negative_tiny": [
        "control_canonical_w2:negative_metric:distributed_loss_spread"
    ],
    "recompute_max_negative_tiny": [
        "control_canonical_w2:negative_recomputation:max_abs_error"
    ],
    "residual_max_negative_tiny": [
        "control_canonical_w2:negative_residual:rank_grad_tau_max_abs_error"
    ],
    "residual_abs_negative_tiny": [
        "control_canonical_w2:negative_residual:ranks[0].abs_error"
    ],
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_manifest() -> dict[str, str]:
    return {path: _sha256_file(REPO / path) for path in SUBJECT_PATHS}


def _source_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("unable to read the source commit")
    return proc.stdout.strip()


def _commit_manifest(commit: str, paths: tuple[str, ...]) -> dict[str, str] | None:
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        return None
    manifest: dict[str, str] = {}
    for path in paths:
        proc = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=REPO,
            capture_output=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        manifest[path] = hashlib.sha256(proc.stdout).hexdigest()
    return manifest


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _additional_case_reasons(case: dict[str, Any]) -> list[str]:
    """Checks not enforced by the preceding cumulative case gate."""

    reasons: list[str] = []
    elapsed = case.get("elapsed_s")
    if not _is_finite_number(elapsed) or float(elapsed) <= 0.0:
        reasons.append("elapsed_not_positive_finite")
    elif float(elapsed) > MAX_ELAPSED_S:
        reasons.append("elapsed_above_limit")

    summary = case.get("summary")
    if not isinstance(summary, dict):
        return reasons
    environment = summary.get("environment")
    if not isinstance(environment, dict) or environment.get("gloo_available") is not True:
        reasons.append("environment_gloo_not_bool")
    checks = summary.get("checks")
    if not isinstance(checks, dict) or not all(type(value) is bool for value in checks.values()):
        reasons.append("checks_not_boolean")

    metrics = summary.get("metrics")
    if isinstance(metrics, dict):
        for key in NONNEGATIVE_METRIC_KEYS:
            value = metrics.get(key)
            if _is_finite_number(value) and float(value) < 0.0:
                reasons.append(f"negative_metric:{key}")

    recomputation = case.get("recomputation")
    if isinstance(recomputation, dict):
        for key in ("max_abs_error", "raw_scalar_max_abs_error"):
            value = recomputation.get(key)
            if _is_finite_number(value) and float(value) < 0.0:
                reasons.append(f"negative_recomputation:{key}")
        metric_errors = recomputation.get("metric_abs_errors")
        if isinstance(metric_errors, dict):
            for key, value in metric_errors.items():
                if _is_finite_number(value) and float(value) < 0.0:
                    reasons.append(f"negative_recomputation:metric_abs_errors:{key}")

    residual = case.get("residual_recomputation")
    if isinstance(residual, dict):
        value = residual.get("rank_grad_tau_max_abs_error")
        if _is_finite_number(value) and float(value) < 0.0:
            reasons.append("negative_residual:rank_grad_tau_max_abs_error")
        rows = residual.get("ranks")
        if isinstance(rows, list):
            for index, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                value = row.get("abs_error")
                if _is_finite_number(value) and float(value) < 0.0:
                    reasons.append(f"negative_residual:ranks[{index}].abs_error")
    return reasons


def strict_case_gate(
    case: dict[str, Any],
    expected_source_commit: str,
    expected_subject_sha256: dict[str, str],
    expected_control: str | None = None,
) -> tuple[bool, list[str]]:
    """Cumulative case gate: preceding checks plus nested semantic checks."""

    accepted, reasons = legacy.strict_case_gate(
        case, expected_source_commit, expected_subject_sha256, expected_control
    )
    if not accepted:
        return False, reasons
    reasons = _additional_case_reasons(case)
    return not reasons, reasons


def apply_mutation(canonical: dict[str, Any], name: str) -> dict[str, Any]:
    """Apply one predeclared nested-contract mutation to a real audit bundle."""

    if name not in MUTATIONS:
        raise KeyError(name)
    evidence = copy.deepcopy(canonical)
    target = evidence["target"]
    case = target["controls"]["canonical_w2"]
    if name == "summary_extra_key":
        target["summary"]["engineering_usable"] = True
    elif name == "summary_float_counts":
        for key in COUNT_KEYS:
            target["summary"][key] = float(target["summary"][key])
    elif name == "predeclared_float_targets":
        for key in PREDECLARED_TARGET_KEYS:
            target["predeclared"][key] = float(target["predeclared"][key])
    elif name == "summary_max_negative_tiny":
        target["summary"]["max_recompute_abs_error"] = -1.0e-13
    elif name == "checks_int":
        for key in case["summary"]["checks"]:
            case["summary"]["checks"][key] = 1
    elif name == "legal_results_int":
        target["legal_results"]["canonical_w2"]["accepted"] = 1
    elif name == "elapsed_huge":
        case["elapsed_s"] = 1.0e300
    elif name == "metric_negative_tiny":
        case["summary"]["metrics"]["distributed_final_rel_error"] = -1.0e-13
    elif name == "loss_spread_negative_tiny":
        case["summary"]["metrics"]["distributed_loss_spread"] = -1.0e-13
    elif name == "recompute_max_negative_tiny":
        case["recomputation"]["max_abs_error"] = -1.0e-13
    elif name == "residual_max_negative_tiny":
        case["residual_recomputation"]["rank_grad_tau_max_abs_error"] = -1.0e-13
    elif name == "residual_abs_negative_tiny":
        case["residual_recomputation"]["ranks"][0]["abs_error"] = -1.0e-13
    if name in CASE_MUTATION_NAMES:
        reason = FINDING_REASON_CODES[name][0].split(":", 1)[1]
        evidence["legal_results"]["canonical_w2"] = {"accepted": False, "reasons": [reason]}
    return evidence


def _expected_predeclared() -> dict[str, Any]:
    return {
        "legal_controls": [item[0] for item in LEGAL_CONTROLS],
        "invalid_variants": list(MUTATIONS),
        "thresholds": EXPECTED_THRESHOLDS,
        "metric_abs_tol": legacy.METRIC_ABS_TOL,
        "max_elapsed_s": MAX_ELAPSED_S,
        "naive_false_accept_target": len(MUTATIONS),
        "strict_reject_target": len(MUTATIONS),
        "legal_accept_target": len(LEGAL_CONTROLS),
    }


def _target_contract_reasons(target: Any) -> list[str]:
    if not isinstance(target, dict):
        return ["target_not_object"]
    reasons: list[str] = []
    summary = target.get("summary")
    if not isinstance(summary, dict) or set(summary) != SUMMARY_KEYS:
        reasons.append("target_summary_keys_mismatch")
    elif not all(_is_int(summary.get(key)) for key in COUNT_KEYS):
        reasons.append("target_summary_count_type")
    elif _is_finite_number(summary.get("max_recompute_abs_error")) and float(
        summary["max_recompute_abs_error"]
    ) < 0.0:
        reasons.append("target_summary_max_error_negative")
    predeclared = target.get("predeclared")
    if not isinstance(predeclared, dict) or not all(
        _is_int(predeclared.get(key)) for key in PREDECLARED_TARGET_KEYS
    ):
        reasons.append("target_predeclared_target_type")
    legal_results = target.get("legal_results")
    if not isinstance(legal_results, dict) or set(legal_results) != set(CONTROL_BY_NAME):
        reasons.append("target_legal_result_set_mismatch")
    else:
        for name, result in legal_results.items():
            if not isinstance(result, dict) or type(result.get("accepted")) is not bool:
                reasons.append("target_legal_result_not_boolean")
                break
            if not _is_string_list(result.get("reasons")):
                reasons.append("target_legal_result_reasons_invalid")
                break
    return reasons


def _evaluate_mutation(
    canonical: dict[str, Any], name: str, source_commit: str, subject_sha256: dict[str, str]
) -> dict[str, Any]:
    mutated = apply_mutation(canonical, name)
    naive_accepted, _ = legacy.strict_bundle_gate(mutated["target"])
    strict_accepted, reasons = strict_bundle_gate(
        mutated, validate_findings=False, validate_target_findings=False
    )
    return {
        "naive_accepted": bool(naive_accepted),
        "strict_accepted": bool(strict_accepted),
        "reasons": reasons,
    }


def _evaluate_task(args: tuple[dict[str, Any], str, str, dict[str, str]]) -> tuple[str, dict[str, Any]]:
    evidence, name, source_commit, subject_sha256 = args
    return name, _evaluate_mutation(evidence, name, source_commit, subject_sha256)


def _evaluate_mutations(
    evidence: dict[str, Any], source_commit: str, subject_sha256: dict[str, str]
) -> dict[str, dict[str, Any]]:
    tasks = [(evidence, name, source_commit, subject_sha256) for name in MUTATIONS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(_evaluate_task, tasks))


def _finding_record_reasons(evidence: dict[str, Any]) -> list[str]:
    findings = evidence.get("findings")
    if not isinstance(findings, dict) or set(findings) != set(MUTATIONS):
        return ["finding_set_mismatch"]
    reasons: list[str] = []
    for name in MUTATIONS:
        finding = findings.get(name)
        if not isinstance(finding, dict) or set(finding) != FINDING_KEYS:
            reasons.append(f"finding_{name}_keys_mismatch")
            continue
        if finding.get("naive_accepted") is not True:
            reasons.append(f"finding_{name}_naive_not_accepted")
        if finding.get("strict_accepted") is not False:
            reasons.append(f"finding_{name}_strict_not_rejected")
        if finding.get("reasons") != FINDING_REASON_CODES[name]:
            reasons.append(f"finding_{name}_reasons_mismatch")
    return reasons


def strict_bundle_gate(
    evidence: dict[str, Any],
    *,
    validate_findings: bool = True,
    validate_target_findings: bool = True,
) -> tuple[bool, list[str]]:
    """Validate the complete nested-contract audit bundle."""

    reasons: list[str] = []
    if not isinstance(evidence, dict):
        return False, ["bundle_not_object"]
    if set(evidence) != BUNDLE_KEYS:
        reasons.append("bundle_keys_mismatch")
    if evidence.get("schema") != SCHEMA:
        reasons.append("bundle_schema_mismatch")
    if evidence.get("audited_module") != AUDIT_MODULE:
        reasons.append("audited_module_mismatch")
    if evidence.get("target_module") != legacy.AUDIT_MODULE:
        reasons.append("target_module_mismatch")

    source_commit = evidence.get("source_commit")
    if not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        reasons.append("bundle_source_commit_format")
        source_commit = ""
    subject = evidence.get("subject_sha256")
    if subject != _source_manifest():
        reasons.append("bundle_subject_manifest_mismatch")
    if _commit_manifest(source_commit, SUBJECT_PATHS) != subject:
        reasons.append("bundle_source_commit_manifest_mismatch")

    target = evidence.get("target")
    target_accepted, target_reasons = legacy.strict_bundle_gate(
        target, validate_findings=validate_target_findings
    )
    if not target_accepted:
        reasons.extend("target:" + reason for reason in target_reasons)
    target_source_commit = ""
    if isinstance(target, dict):
        target_source_commit = target.get("source_commit", "")
        if not isinstance(target_source_commit, str) or re.fullmatch(
            r"[0-9a-f]{40}", target_source_commit
        ) is None:
            reasons.append("target_source_commit_format")
            target_source_commit = ""
        expected_target_subject = (
            {path: subject[path] for path in TARGET_SUBJECT_PATHS}
            if isinstance(subject, dict) and all(path in subject for path in TARGET_SUBJECT_PATHS)
            else {}
        )
        if target.get("subject_sha256") != expected_target_subject:
            reasons.append("target_subject_manifest_mismatch")
        if _commit_manifest(target_source_commit, TARGET_SUBJECT_PATHS) != target.get(
            "subject_sha256"
        ):
            reasons.append("target_source_commit_manifest_mismatch")
    reasons.extend(_target_contract_reasons(target))

    expected_predeclared = _expected_predeclared()
    predeclared = evidence.get("predeclared")
    if predeclared != expected_predeclared:
        reasons.append("predeclared_mismatch")
    elif not isinstance(predeclared, dict) or set(predeclared) != PREDECLARED_KEYS:
        reasons.append("predeclared_keys_mismatch")
    elif not all(_is_int(predeclared.get(key)) for key in PREDECLARED_TARGET_KEYS):
        reasons.append("predeclared_target_type")

    case_subject = (
        {path: subject[path] for path in TARGET_CASE_SUBJECT_PATHS}
        if isinstance(subject, dict) and all(path in subject for path in TARGET_CASE_SUBJECT_PATHS)
        else {}
    )
    controls = target.get("controls") if isinstance(target, dict) else None
    actual_legal_results: dict[str, dict[str, Any]] = {}
    if not isinstance(controls, dict) or set(controls) != set(CONTROL_BY_NAME):
        reasons.append("control_set_mismatch")
        controls = controls if isinstance(controls, dict) else {}
    for name in CONTROL_BY_NAME:
        accepted, case_reasons = strict_case_gate(
            controls.get(name, {}), target_source_commit, case_subject, expected_control=name
        )
        actual_legal_results[name] = {"accepted": accepted, "reasons": case_reasons}
        if not accepted:
            reasons.append(f"control_{name}:" + ",".join(case_reasons))
    legal_results = evidence.get("legal_results")
    if legal_results != actual_legal_results:
        reasons.append("legal_results_mismatch")
    elif not isinstance(legal_results, dict) or not all(
        type(result.get("accepted")) is bool and _is_string_list(result.get("reasons"))
        for result in legal_results.values()
    ):
        reasons.append("legal_result_type_mismatch")

    reasons.extend(_finding_record_reasons(evidence))
    if validate_findings and not reasons:
        findings = evidence["findings"]
        expected_findings = _evaluate_mutations(evidence, source_commit, subject)
        for name in MUTATIONS:
            if findings[name] != expected_findings[name]:
                reasons.append(f"finding_{name}_recompute_mismatch")

    summary = evidence.get("summary")
    expected_summary = {
        "n_controls": len(LEGAL_CONTROLS),
        "n_controls_accepted": len(LEGAL_CONTROLS),
        "n_mutations": len(MUTATIONS),
        "n_naive_false_accepts": len(MUTATIONS),
        "n_strict_rejections": len(MUTATIONS),
    }
    if not isinstance(summary, dict) or set(summary) != SUMMARY_KEYS:
        reasons.append("summary_keys_mismatch")
    else:
        for key, expected in expected_summary.items():
            if not _is_int(summary.get(key)) or summary.get(key) != expected:
                reasons.append(f"summary_{key}_mismatch")
        max_error = summary.get("max_recompute_abs_error")
        if not _is_finite_number(max_error) or float(max_error) < 0.0:
            reasons.append("summary_max_recompute_error_invalid")
    if evidence.get("passed") is not True:
        reasons.append("bundle_not_passed")
    return not reasons, reasons


def collect_evidence(root: Path, target: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run or load the real preceding collector and freeze the nested-contract audit."""

    source_commit = _source_commit()
    subject_sha256 = _source_manifest()
    if _commit_manifest(source_commit, SUBJECT_PATHS) != subject_sha256:
        raise RuntimeError("commit the audit sources before collecting evidence")
    target = copy.deepcopy(target) if target is not None else legacy.collect_evidence(root)
    legacy_subject = {path: subject_sha256[path] for path in TARGET_SUBJECT_PATHS}
    case_subject = {path: subject_sha256[path] for path in TARGET_CASE_SUBJECT_PATHS}
    target_source_commit = target.get("source_commit", "")
    if target.get("subject_sha256") != legacy_subject or _commit_manifest(
        target_source_commit, TARGET_SUBJECT_PATHS
    ) != target.get("subject_sha256"):
        raise RuntimeError("preceding collector source identity mismatch")

    legal_results: dict[str, dict[str, Any]] = {}
    for name in CONTROL_BY_NAME:
        accepted, reasons = strict_case_gate(
            target["controls"][name], target_source_commit, case_subject, expected_control=name
        )
        legal_results[name] = {"accepted": accepted, "reasons": reasons}

    evidence: dict[str, Any] = {
        "schema": SCHEMA,
        "audited_module": AUDIT_MODULE,
        "target_module": legacy.AUDIT_MODULE,
        "source_commit": source_commit,
        "subject_sha256": subject_sha256,
        "target": target,
        "predeclared": _expected_predeclared(),
        "legal_results": legal_results,
        "findings": {
            name: {
                "naive_accepted": True,
                "strict_accepted": False,
                "reasons": list(FINDING_REASON_CODES[name]),
            }
            for name in MUTATIONS
        },
        "summary": {
            "n_controls": len(LEGAL_CONTROLS),
            "n_controls_accepted": len(LEGAL_CONTROLS),
            "n_mutations": len(MUTATIONS),
            "n_naive_false_accepts": len(MUTATIONS),
            "n_strict_rejections": len(MUTATIONS),
            "max_recompute_abs_error": target["summary"]["max_recompute_abs_error"],
        },
        "passed": True,
    }
    findings = _evaluate_mutations(evidence, source_commit, subject_sha256)
    evidence["findings"] = findings
    evidence["summary"] = {
        "n_controls": len(LEGAL_CONTROLS),
        "n_controls_accepted": sum(item["accepted"] for item in legal_results.values()),
        "n_mutations": len(MUTATIONS),
        "n_naive_false_accepts": sum(item["naive_accepted"] for item in findings.values()),
        "n_strict_rejections": sum(not item["strict_accepted"] for item in findings.values()),
        "max_recompute_abs_error": target["summary"]["max_recompute_abs_error"],
    }
    evidence["passed"] = bool(
        evidence["summary"]["n_controls_accepted"] == len(LEGAL_CONTROLS)
        and evidence["summary"]["n_naive_false_accepts"] == len(MUTATIONS)
        and evidence["summary"]["n_strict_rejections"] == len(MUTATIONS)
    )
    accepted, reasons = strict_bundle_gate(
        evidence, validate_findings=False, validate_target_findings=False
    )
    if not accepted:
        raise RuntimeError("cumulative gate rejected collected evidence: " + ",".join(reasons))
    return evidence


def render_report(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# DONE — X251 audits periodic-AD nested contracts: 12/12 false accepts, 12/12 strict rejections",
        "",
        "**Status: implementation complete, pending independent verification. No engineering-acceptance claim.**",
        "",
        "## 1. Case introduction",
        "",
        "The target is the periodic z-sharded automatic-differentiation evidence gate from "
        "`theme_adapp_1230_1713_09_periodic_ad_residual_audit`. Its four real controls cover "
        "two-rank canonical, uneven three-rank, singleton six-rank, and one-step two-rank rollouts. "
        "The audit question is whether nested Python equality and missing semantic bounds allow "
        "distorted evidence to enter the SUBOFF geometry/wall-parameter optimization chain.",
        "",
        "## 2. Method",
        "",
        "1. Run the preceding collector unchanged, or load its source-bound canonical bundle, to obtain real rank records.",
        "2. Apply twelve predeclared single-concept mutations to the preceding bundle.",
        "3. Evaluate the preceding default bundle gate and the cumulative X251 gate on each mutation.",
        "4. Enforce exact summary keys, integer counts, boolean flags, nonnegative error quantities, "
        "and `0 < elapsed_s <= 120` seconds.",
        "5. Recompute archived findings instead of trusting their flags.",
        "",
        "## 3. Computation results",
        "",
        "| quantity | measured | target |",
        "|---|---:|---:|",
        f"| legal controls accepted | {summary['n_controls_accepted']}/{summary['n_controls']} | 4/4 |",
        f"| preceding-gate false accepts | {summary['n_naive_false_accepts']}/{summary['n_mutations']} | 12/12 |",
        f"| cumulative-gate rejections | {summary['n_strict_rejections']}/{summary['n_mutations']} | 12/12 |",
        f"| maximum recomputation absolute error | {summary['max_recompute_abs_error']:.3e} | <=1e-12 |",
        "",
        "| mutation | preceding gate accepted | cumulative gate accepted | cumulative reason |",
        "|---|---|---|---|",
    ]
    for name in evidence["predeclared"]["invalid_variants"]:
        finding = evidence["findings"][name]
        lines.append(
            f"| {name} | {finding['naive_accepted']} | {finding['strict_accepted']} | "
            f"{', '.join(finding['reasons'])} |"
        )
    lines.extend(
        [
            "",
            "## 4. Result figure",
            "",
            "No field cloud map is produced because this is a static evidence-contract audit rather "
            "than a physical field calculation. The progress report embeds a mutation plot generated "
            "from the evidence JSON; the JSON remains the numerical source of truth.",
            "",
            "## 5. Notes and limitations",
            "",
            "- The preceding gate's numerical recomputation remains in force; X251 adds nested type "
            "and semantic checks rather than replacing the rank/gradient evidence contract.",
            "- Pilot deviation: `environment_gloo_int` was rejected by the preceding default gate "
            "during findings recomputation and was replaced before the main audit by "
            "`summary_max_negative_tiny`; thresholds and the twelve-mutation count are unchanged.",
            "- The 120 s elapsed-time bound is the preceding collector's subprocess timeout, not a "
            "performance target.",
            "- Checks not run: multi-node rendezvous, large grids, long rollouts, performance scaling, "
            "nonperiodic boundaries, and physical drag accuracy. These are unknown/not_run, not passed.",
            "- The executor implemented and ran the audit. Independent review remains required.",
            "",
            "## 6. Error judgement",
            "",
            "The reference is the repository's real periodic rollout and the preceding gate's "
            "recomputed metrics. The cumulative equivalence tolerance remains 1e-12. A physical "
            "`<3%` drag-accuracy judgement is **not applicable** to this evidence-contract task.",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  python3 -m tensorlbm.theme_adapp_1230_2027_44_periodic_ad_nested_audit --check \\",
            "  --target docs/theme-adapp-1230-2027-44/preceding_evidence.json \\",
            "  --output docs/theme-adapp-1230-2027-44/evidence.json \\",
            "  --report docs/theme-adapp-1230-2027-44/REPORT.md",
            "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  python3 -m pytest -q tests/test_theme_adapp_1230_2027_44_periodic_ad_nested_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the full audit and enforce gates")
    parser.add_argument("--output", default="docs/theme-adapp-1230-2027-44/evidence.json")
    parser.add_argument("--report", default="docs/theme-adapp-1230-2027-44/REPORT.md")
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--target", default=None, help="load a preceding evidence JSON instead of rerunning it")
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("--check is required")
    if args.target:
        target = json.loads(Path(args.target).read_text(encoding="utf-8"))
        evidence = collect_evidence(Path("."), target=target)
    elif args.work_dir:
        root = Path(args.work_dir)
        root.mkdir(parents=True, exist_ok=True)
        evidence = collect_evidence(root)
    else:
        with tempfile.TemporaryDirectory(prefix="periodic-ad-nested-") as tmp:
            evidence = collect_evidence(Path(tmp))
    output = Path(args.output)
    report = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")
    report.write_text(render_report(evidence), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": evidence["passed"],
                "summary": evidence["summary"],
                "output": str(output),
                "report": str(report),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
