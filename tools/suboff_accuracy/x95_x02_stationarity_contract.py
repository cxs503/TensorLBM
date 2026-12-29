#!/usr/bin/env python3
"""Audit X02 scalar stationarity diagnostics and provide a strict reference gate.

The audit executes the unchanged X02 helper on predeclared invalid and legal
controls, then replays every committed X02 row through an independent strict
validator.  It runs no solver and requests no remote compute.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import numbers
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
X02_GENERATOR = "tools/suboff_accuracy/x02_literature_table.py"
X02_TABLE = "docs/suboff_accuracy/X02_literature_table.json"
X65_EVIDENCE = "docs/suboff_accuracy/X65_x02_completeness_audit.json"
PREREG = "docs/suboff_accuracy/X95_prereg.md"
DEFAULT_OUT = "docs/suboff_accuracy/X95_x02_stationarity_contract.md"
PAYLOAD_BEGIN = "<!-- X95_PAYLOAD_BEGIN -->"
PAYLOAD_END = "<!-- X95_PAYLOAD_END -->"
SCHEMA = "suboff-accuracy-x95-x02-stationarity-contract/v1"

STEADY = "定常"
NOT_STEADY = "未定常"
WITHHELD = "WITHHELD"
INVALID = "INVALID"

METRICS: dict[str, dict[str, Any]] = {
    "warmup_flow_through": {"threshold": 2.0, "direction": "min", "minimum": 0.0, "maximum": None},
    "sample_fraction": {"threshold": 0.20, "direction": "min", "minimum": 0.0, "maximum": 1.0},
    "half_mean_drift_pct": {"threshold": 2.0, "direction": "max", "minimum": 0.0, "maximum": None},
    "linear_trend_pct": {"threshold": 1.0, "direction": "max", "minimum": 0.0, "maximum": None},
    "ci95_pct": {"threshold": 1.0, "direction": "max", "minimum": 0.0, "maximum": None},
}


def _sha256(path: str | Path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def _load_x02() -> Any:
    path = ROOT / X02_GENERATOR
    spec = importlib.util.spec_from_file_location("_x95_x02_target", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X02 generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, complex):
        return {"__complex__": [value.real, value.imag]}
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"__type__": type(value).__name__, "__repr__": repr(value)}


def _valid_control(**overrides: Any) -> dict[str, Any]:
    values = {
        "warmup_flow_through": 2.0,
        "sample_fraction": 0.5,
        "half_mean_drift_pct": 0.0,
        "linear_trend_pct": 0.0,
        "ci95_pct": 0.0,
    }
    values.update(overrides)
    return values


def invalid_cases() -> list[dict[str, Any]]:
    nan = float("nan")
    inf = float("inf")
    return [
        {"id": "all_nan", "class": "nonfinite", "inputs": _valid_control(**{name: nan for name in METRICS})},
        {"id": "warmup_nan", "class": "nonfinite", "inputs": _valid_control(warmup_flow_through=nan)},
        {"id": "sample_nan", "class": "nonfinite", "inputs": _valid_control(sample_fraction=nan)},
        {"id": "drift_nan", "class": "nonfinite", "inputs": _valid_control(half_mean_drift_pct=nan)},
        {"id": "trend_nan", "class": "nonfinite", "inputs": _valid_control(linear_trend_pct=nan)},
        {"id": "ci_nan", "class": "nonfinite", "inputs": _valid_control(ci95_pct=nan)},
        {
            "id": "boolean_diagnostics",
            "class": "boolean",
            "inputs": _valid_control(sample_fraction=True, half_mean_drift_pct=False, linear_trend_pct=False, ci95_pct=False),
        },
        {
            "id": "numeric_strings",
            "class": "non_real",
            "inputs": _valid_control(warmup_flow_through="2.0", sample_fraction="0.5", half_mean_drift_pct="0", linear_trend_pct="0", ci95_pct="0"),
        },
        {"id": "complex_metric", "class": "non_real", "inputs": _valid_control(warmup_flow_through=2.0 + 0.0j)},
        {"id": "dict_metric", "class": "container", "inputs": _valid_control(warmup_flow_through={})},
        {"id": "list_metric", "class": "container", "inputs": _valid_control(warmup_flow_through=[])},
        {"id": "all_positive_infinity", "class": "nonfinite", "inputs": _valid_control(**{name: inf for name in METRICS})},
        {"id": "all_negative_infinity", "class": "nonfinite", "inputs": _valid_control(**{name: -inf for name in METRICS})},
        {"id": "negative_warmup", "class": "out_of_domain", "inputs": _valid_control(warmup_flow_through=-1.0)},
        {"id": "negative_sample_fraction", "class": "out_of_domain", "inputs": _valid_control(sample_fraction=-0.1)},
        {"id": "sample_fraction_above_one", "class": "out_of_domain", "inputs": _valid_control(sample_fraction=1.1)},
        {"id": "negative_half_drift", "class": "out_of_domain", "inputs": _valid_control(half_mean_drift_pct=-0.1)},
        {"id": "negative_trend", "class": "out_of_domain", "inputs": _valid_control(linear_trend_pct=-0.1)},
        {"id": "negative_ci95", "class": "out_of_domain", "inputs": _valid_control(ci95_pct=-0.1)},
        {"id": "ci95_positive_infinity", "class": "nonfinite", "inputs": _valid_control(ci95_pct=inf)},
    ]


def legal_cases() -> list[dict[str, Any]]:
    cases = [
        {"id": "exact_thresholds", "expected": STEADY, "inputs": _valid_control(sample_fraction=0.20, half_mean_drift_pct=2.0, linear_trend_pct=1.0, ci95_pct=1.0)},
        {"id": "just_inside", "expected": STEADY, "inputs": _valid_control(warmup_flow_through=2.000001, sample_fraction=0.200001, half_mean_drift_pct=1.999999, linear_trend_pct=0.999999, ci95_pct=0.999999)},
        {"id": "warmup_below", "expected": NOT_STEADY, "inputs": _valid_control(warmup_flow_through=1.999999)},
        {"id": "sample_below", "expected": NOT_STEADY, "inputs": _valid_control(sample_fraction=0.199999)},
        {"id": "drift_above", "expected": NOT_STEADY, "inputs": _valid_control(half_mean_drift_pct=2.000001)},
        {"id": "trend_above", "expected": NOT_STEADY, "inputs": _valid_control(linear_trend_pct=1.000001)},
        {"id": "ci_above", "expected": NOT_STEADY, "inputs": _valid_control(ci95_pct=1.000001)},
        {"id": "all_missing", "expected": WITHHELD, "inputs": {name: None for name in METRICS}},
        {"id": "warmup_missing", "expected": WITHHELD, "inputs": _valid_control(warmup_flow_through=None)},
        {"id": "sample_missing", "expected": WITHHELD, "inputs": _valid_control(sample_fraction=None)},
        {"id": "drift_missing", "expected": WITHHELD, "inputs": _valid_control(half_mean_drift_pct=None)},
        {"id": "trend_missing", "expected": WITHHELD, "inputs": _valid_control(linear_trend_pct=None)},
        {"id": "ci_missing", "expected": WITHHELD, "inputs": _valid_control(ci95_pct=None)},
        {"id": "warmup_fail_and_missing", "expected": NOT_STEADY, "inputs": _valid_control(warmup_flow_through=1.0, ci95_pct=None)},
        {"id": "sample_fail_and_missing", "expected": NOT_STEADY, "inputs": _valid_control(sample_fraction=0.1, ci95_pct=None)},
        {"id": "drift_fail_and_missing", "expected": NOT_STEADY, "inputs": _valid_control(half_mean_drift_pct=3.0, ci95_pct=None)},
        {"id": "trend_fail_and_missing", "expected": NOT_STEADY, "inputs": _valid_control(linear_trend_pct=2.0, ci95_pct=None)},
        {"id": "ci_fail_and_missing", "expected": NOT_STEADY, "inputs": _valid_control(ci95_pct=2.0, linear_trend_pct=None)},
        {"id": "zero_warmup_and_metrics", "expected": NOT_STEADY, "inputs": _valid_control(warmup_flow_through=0.0, sample_fraction=0.0)},
        {"id": "fractional_valid", "expected": STEADY, "inputs": _valid_control(warmup_flow_through=2.5, sample_fraction=0.25, half_mean_drift_pct=1.5, linear_trend_pct=0.5, ci95_pct=0.5)},
    ]
    for case in cases:
        case["inputs"] = {name: case["inputs"].get(name) for name in METRICS}
    return cases


def assess_stationarity_strict(
    *,
    warmup_flow_through: Any,
    sample_fraction: Any,
    half_mean_drift_pct: Any,
    ci95_pct: Any,
    linear_trend_pct: Any,
) -> dict[str, Any]:
    """Validate five scalar diagnostics without coercing non-real values."""

    supplied = {
        "warmup_flow_through": warmup_flow_through,
        "sample_fraction": sample_fraction,
        "half_mean_drift_pct": half_mean_drift_pct,
        "linear_trend_pct": linear_trend_pct,
        "ci95_pct": ci95_pct,
    }
    normalized: dict[str, float | None] = {}
    invalid: dict[str, str] = {}
    missing: list[str] = []
    failed: list[str] = []

    for name, value in supplied.items():
        rule = METRICS[name]
        if value is None:
            normalized[name] = None
            missing.append(name)
            continue
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            normalized[name] = None
            invalid[name] = "not_real"
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            normalized[name] = None
            invalid[name] = "not_real"
            continue
        if not math.isfinite(number):
            normalized[name] = None
            invalid[name] = "nonfinite"
            continue
        minimum = float(rule["minimum"])
        maximum = rule["maximum"]
        if number < minimum or (maximum is not None and number > float(maximum)):
            normalized[name] = None
            invalid[name] = "out_of_domain"
            continue
        normalized[name] = number
        threshold = float(rule["threshold"])
        if rule["direction"] == "min" and number < threshold:
            failed.append(f"{name}<{threshold}")
        elif rule["direction"] == "max" and number > threshold:
            failed.append(f"{name}>{threshold}")

    if invalid:
        status = INVALID
    elif failed:
        status = NOT_STEADY
    elif missing:
        status = WITHHELD
    else:
        status = STEADY

    return {
        "valid": not invalid,
        "status": status,
        "stationary": status == STEADY,
        "values": normalized,
        "invalid_checks": invalid,
        "failed_checks": failed,
        "missing_checks": missing,
        "thresholds": {
            "min_warmup_flow_through": METRICS["warmup_flow_through"]["threshold"],
            "min_sample_fraction": METRICS["sample_fraction"]["threshold"],
            "max_half_mean_drift_pct": METRICS["half_mean_drift_pct"]["threshold"],
            "max_linear_trend_pct": METRICS["linear_trend_pct"]["threshold"],
            "max_ci95_pct": METRICS["ci95_pct"]["threshold"],
        },
    }


def _run_x02(module: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    try:
        result = module._assess_stationarity(**inputs)
    except Exception as exc:  # defensive: the audit records the exact failure class
        return {"status": None, "failed_checks": [], "missing_checks": [], "exception": type(exc).__name__}
    return {
        "status": result.get("status"),
        "failed_checks": result.get("failed_checks"),
        "missing_checks": result.get("missing_checks"),
        "exception": None,
    }


def _audit_invalid(module: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in invalid_cases():
        x02 = _run_x02(module, case["inputs"])
        strict = assess_stationarity_strict(**case["inputs"])
        rows.append(
            {
                "id": case["id"],
                "class": case["class"],
                "inputs": _json_safe(case["inputs"]),
                "x02": x02,
                "x95": {
                    "status": strict["status"],
                    "valid": strict["valid"],
                    "invalid_checks": strict["invalid_checks"],
                },
                "x02_false_steady": x02["status"] == STEADY,
                "x02_crash": x02["exception"] is not None,
                "x02_invalid_accepted": x02["status"] in {STEADY, NOT_STEADY, WITHHELD},
                "x95_rejected": strict["status"] == INVALID and strict["valid"] is False,
            }
        )
    return rows


def _audit_legal(module: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in legal_cases():
        x02 = _run_x02(module, case["inputs"])
        strict = assess_stationarity_strict(**case["inputs"])
        rows.append(
            {
                "id": case["id"],
                "expected": case["expected"],
                "inputs": _json_safe(case["inputs"]),
                "x02": x02,
                "x95": {"status": strict["status"], "valid": strict["valid"]},
                "agreement": x02["status"] == strict["status"] == case["expected"],
            }
        )
    return rows


def _audit_real_table(module: Any) -> dict[str, Any]:
    table = json.loads((ROOT / X02_TABLE).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for row in table["simulation_rows"]:
        stat = row["stationarity"]
        inputs = {name: stat.get(name) for name in METRICS}
        strict = assess_stationarity_strict(**inputs)
        expected_gate = bool(
            row["comparable_to_main_anchor"]
            and strict["status"] == STEADY
            and row["within_5pct_arithmetic"]
        )
        rows.append(
            {
                "row_id": row["row_id"],
                "x02_status": stat["status"],
                "x95_status": strict["status"],
                "status_agreement": stat["status"] == strict["status"],
                "x02_gate_eligible": row["gate_eligible"],
                "x95_gate_eligible": expected_gate,
                "gate_agreement": row["gate_eligible"] == expected_gate,
                "max_numeric_difference": max(
                    (
                        abs(float(strict["values"][name]) - float(stat[name]))
                        for name in METRICS
                        if stat.get(name) is not None
                    ),
                    default=0.0,
                ),
            }
        )
    return {
        "n_rows": len(rows),
        "n_status_agreements": sum(row["status_agreement"] for row in rows),
        "n_gate_agreements": sum(row["gate_agreement"] for row in rows),
        "n_stationary": sum(row["x95_status"] == STEADY for row in rows),
        "n_not_stationary": sum(row["x95_status"] == NOT_STEADY for row in rows),
        "n_withheld": sum(row["x95_status"] == WITHHELD for row in rows),
        "n_invalid": sum(row["x95_status"] == INVALID for row in rows),
        "n_gate_eligible": sum(row["x95_gate_eligible"] for row in rows),
        "n_comparable_main_anchor_rows": sum(
            row["comparable_to_main_anchor"] for row in table["simulation_rows"]
        ),
        "rows": rows,
    }


def build_payload() -> dict[str, Any]:
    module = _load_x02()
    invalid = _audit_invalid(module)
    legal = _audit_legal(module)
    real = _audit_real_table(module)
    n_false_steady = sum(row["x02_false_steady"] for row in invalid)
    n_crashes = sum(row["x02_crash"] for row in invalid)
    n_invalid_accepted = sum(row["x02_invalid_accepted"] for row in invalid)
    n_invalid_not_stationary = sum(row["x02"]["status"] == NOT_STEADY for row in invalid)
    return {
        "schema": SCHEMA,
        "generator_sha256": _sha256(Path(__file__)),
        "reviewed": {
            "x02_generator": X02_GENERATOR,
            "x02_generator_sha256": _sha256(X02_GENERATOR),
            "x02_table": X02_TABLE,
            "x02_table_sha256": _sha256(X02_TABLE),
            "x65_evidence": X65_EVIDENCE,
            "x65_evidence_sha256": _sha256(X65_EVIDENCE),
            "prereg": PREREG,
            "prereg_sha256": _sha256(PREREG),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "kind": "local deterministic function and JSON audit",
            "independence_limitations": [
                "Same executor and working-tree context; no second-model or external review has been performed.",
                "The strict gate validates scalar diagnostics, not the physical correctness of a C_T series.",
                "No source record was re-simulated and no primary-source transcription was repeated.",
            ],
        },
        "invalid_audit": {
            "n_cases": len(invalid),
            "n_x02_false_steady": n_false_steady,
            "n_x02_crashes": n_crashes,
            "n_x02_invalid_accepted": n_invalid_accepted,
            "n_x02_invalid_not_stationary": n_invalid_not_stationary,
            "n_x02_explicit_rejections": len(invalid) - n_invalid_accepted - n_crashes,
            "n_x95_rejections": sum(row["x95_rejected"] for row in invalid),
            "n_x95_false_accepts": sum(not row["x95_rejected"] for row in invalid),
            "n_x95_crashes": 0,
            "rows": invalid,
        },
        "legal_controls": {
            "n_cases": len(legal),
            "n_agreements": sum(row["agreement"] for row in legal),
            "rows": legal,
        },
        "real_table_replay": real,
        "findings": [
            {
                "id": "X95-F1",
                "severity": "HIGH",
                "title": "NaN diagnostics are reported as steady",
                "evidence": "invalid_audit.rows[id=all_nan,warmup_nan,sample_nan,drift_nan,trend_nan,ci_nan]",
                "affected_scope": "Latent X02 helper defect; absent from the committed 26-row table.",
                "remediation": "Reject non-finite metrics before threshold comparison and expose an explicit valid flag.",
            },
            {
                "id": "X95-F2",
                "severity": "HIGH",
                "title": "Boolean diagnostics are coerced through numeric comparison",
                "evidence": "invalid_audit.rows[id=boolean_diagnostics]",
                "affected_scope": "Untyped JSON/configuration ingestion into the X02 helper.",
                "remediation": "Reject bool explicitly before numbers.Real validation.",
            },
            {
                "id": "X95-F3",
                "severity": "HIGH",
                "title": "Strings, complex numbers, and containers crash the helper",
                "evidence": "invalid_audit.rows[id=numeric_strings,complex_metric,dict_metric,list_metric]",
                "affected_scope": "Malformed external diagnostics can abort table construction instead of failing closed.",
                "remediation": "Type-check each metric and return INVALID without raising for data errors.",
            },
            {
                "id": "X95-F4",
                "severity": "MEDIUM",
                "title": "Infinities are accepted as physical diagnostics",
                "evidence": "invalid_audit.rows[id=all_positive_infinity,all_negative_infinity,ci95_positive_infinity]",
                "affected_scope": "Non-finite values can be mislabeled as ordinary not-stationary evidence.",
                "remediation": "Classify non-finite values as INVALID, not as threshold failures.",
            },
            {
                "id": "X95-F5",
                "severity": "MEDIUM",
                "title": "Negative and out-of-range diagnostics can pass or be mislabeled",
                "evidence": "invalid_audit.rows[id=negative_*,sample_fraction_above_one]",
                "affected_scope": "Sample fractions above one and negative drift/trend/CI values can produce steady false passes.",
                "remediation": "Enforce non-negative domains and sample_fraction <= 1 before thresholding.",
            },
        ],
        "summary": {
            "n_invalid_cases": len(invalid),
            "n_x02_false_steady": n_false_steady,
            "n_x02_crashes": n_crashes,
            "n_x02_invalid_accepted": n_invalid_accepted,
            "n_x02_invalid_not_stationary": n_invalid_not_stationary,
            "n_x95_rejections": sum(row["x95_rejected"] for row in invalid),
            "n_legal_controls": len(legal),
            "n_legal_agreements": sum(row["agreement"] for row in legal),
            "n_real_rows": real["n_rows"],
            "n_real_status_agreements": real["n_status_agreements"],
            "n_real_gate_agreements": real["n_gate_agreements"],
            "n_real_stationary": real["n_stationary"],
            "n_real_gate_eligible": real["n_gate_eligible"],
            "predicted_magnitude_matches": (n_false_steady, n_crashes, n_invalid_not_stationary) == (11, 4, 5),
        },
        "checks_not_run": [
            "No solver step, force computation, stationarity time-series reconstruction, or physical C_T accuracy test.",
            "No grid, time, wall-model, boundary, or experimental-reference convergence study.",
            "No remote or accelerated compute; node-hours are zero.",
            "No independent second-model review.",
        ],
        "disposition": {
            "x02": "request_changes_before_external_or_untyped_use",
            "x95": "pending_independent_review",
            "reason": "The committed table is unchanged and valid, but the reusable helper is not fail-closed for invalid diagnostics.",
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    invalid = payload["invalid_audit"]
    legal = payload["legal_controls"]
    real = payload["real_table_replay"]
    lines = [
        "# X95 - X02 scalar stationarity-contract audit",
        "",
        "## Scope and method",
        "",
        "X95 executes the unchanged X02 helper on 20 predeclared invalid diagnostics and 20 legal boundary controls, then replays all 26 committed X02 rows through an independent strict validator. The strict validator rejects booleans, non-real values, non-finite values, negative diagnostics, and sample fractions above one before applying the frozen thresholds. No solver step or remote job is run.",
        "",
        "## Baseline and real-table replay",
        "",
        f"- Real X02 rows replayed: **{real['n_rows']}**.",
        f"- Status agreements: **{real['n_status_agreements']}/{real['n_rows']}**; gate-eligibility agreements: **{real['n_gate_agreements']}/{real['n_rows']}**.",
        f"- Strict classifications: stationary **{real['n_stationary']}**, not stationary **{real['n_not_stationary']}**, withheld **{real['n_withheld']}**, invalid **{real['n_invalid']}**.",
        f"- Gate-eligible rows: **{real['n_gate_eligible']}**; comparable main-anchor rows: **{real['n_comparable_main_anchor_rows']}**.",
        "",
        "## Invalid-diagnostic results",
        "",
        f"- X02 false steady: **{invalid['n_x02_false_steady']}/{invalid['n_cases']}**.",
        f"- X02 crashes: **{invalid['n_x02_crashes']}/{invalid['n_cases']}**.",
        f"- X02 invalid inputs accepted as ordinary diagnostics: **{invalid['n_x02_invalid_accepted']}/{invalid['n_cases']}**; of these, **{invalid['n_x02_invalid_not_stationary']}** were mislabeled not stationary.",
        f"- X95 rejections: **{invalid['n_x95_rejections']}/{invalid['n_cases']}**; false accepts: **{invalid['n_x95_false_accepts']}**; crashes: **{invalid['n_x95_crashes']}**.",
        "",
        "| case | class | X02 outcome | X95 outcome | rejected |",
        "|---|---|---|---|---:|",
    ]
    for row in invalid["rows"]:
        x02 = row["x02"]["status"] if row["x02"]["exception"] is None else f"crash:{row['x02']['exception']}"
        lines.append(f"| {row['id']} | {row['class']} | {x02} | {row['x95']['status']} | {row['x95_rejected']} |")
    lines += [
        "",
        "## Legal boundary controls",
        "",
        f"- Agreements with X02 and the predeclared expected status: **{legal['n_agreements']}/{legal['n_cases']}**.",
        "",
        "| case | expected | X02 | X95 | agreement |",
        "|---|---|---|---|---:|",
    ]
    for row in legal["rows"]:
        lines.append(f"| {row['id']} | {row['expected']} | {row['x02']['status']} | {row['x95']['status']} | {row['agreement']} |")
    lines += [
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in payload["findings"]:
        lines += [
            f"### {finding['id']} - {finding['severity']}: {finding['title']}",
            "",
            f"- Evidence: `{finding['evidence']}`.",
            f"- Affected scope: {finding['affected_scope']}",
            f"- Remediation: {finding['remediation']}",
            "",
        ]
    lines += [
        "## Interpretation and limits",
        "",
        f"- Predicted invalid-case magnitude matched: **{s['predicted_magnitude_matches']}**.",
        "- The committed X02 table contains no invalid diagnostics; this audit does not change its physical conclusions.",
        "- The strict gate validates scalar evidence only. It does not reconstruct C_T histories, compute confidence intervals, or establish physical stationarity.",
        "- No new C_T is produced, so the experimental 3% and 5% accuracy questions are not newly answered.",
        "- Same-executor limitation: independent review remains pending.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "python3 tools/suboff_accuracy/x95_x02_stationarity_contract.py --check",
        "PYTHONPATH=. pytest -q tools/suboff_accuracy/x95_test_x02_stationarity_contract.py",
        "```",
        "",
        "Evidence: `docs/suboff_accuracy/X95_x02_stationarity_contract.md`; the human report and machine-readable appendix are rendered from the same payload.",
        "",
        f"Disposition: **{payload['disposition']['x02']}; {payload['disposition']['x95']}**.",
        "",
        "## Machine-readable payload",
        "",
        PAYLOAD_BEGIN,
        "```json",
        _canonical(payload).rstrip("\n"),
        "```",
        PAYLOAD_END,
        "",
    ]
    return "\n".join(lines)


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_evidence(payload: dict[str, Any], out: str | Path) -> None:
    out_path = ROOT / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_markdown(payload), encoding="utf-8")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _extract_payload(text: str) -> dict[str, Any]:
    if text.count(PAYLOAD_BEGIN) != 1 or text.count(PAYLOAD_END) != 1:
        raise ValueError("payload markers are missing or duplicated")
    body = text.split(PAYLOAD_BEGIN, 1)[1].split(PAYLOAD_END, 1)[0]
    lines = body.strip("\n").splitlines()
    if len(lines) < 3 or lines[0] != "```json" or lines[-1] != "```":
        raise ValueError("payload JSON fence is malformed")
    payload = json.loads("\n".join(lines[1:-1]), object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(payload, dict):
        raise ValueError("payload root is not an object")
    return payload


def check_evidence(out: str | Path = DEFAULT_OUT) -> bool:
    try:
        text = (ROOT / out).read_text(encoding="utf-8")
        actual = _extract_payload(text)
        expected = build_payload()
        if actual != expected:
            return False
        if text != render_markdown(expected):
            return False
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return True


def selftest() -> None:
    payload = build_payload()
    s = payload["summary"]
    assert s["n_invalid_cases"] == 20
    assert s["n_x02_false_steady"] == 11
    assert s["n_x02_crashes"] == 4
    assert s["n_x02_invalid_accepted"] == 16
    assert s["n_x02_invalid_not_stationary"] == 5
    assert s["n_x95_rejections"] == 20
    assert s["n_legal_agreements"] == 20
    assert s["n_real_status_agreements"] == 26
    assert s["n_real_gate_agreements"] == 26
    assert s["n_real_stationary"] == 0
    assert s["n_real_gate_eligible"] == 0
    assert s["predicted_magnitude_matches"] is True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("SELFTEST PASS")
        return 0
    if args.check:
        if not check_evidence(args.out):
            print("CHECK FAIL")
            return 1
        print("CHECK PASS")
        return 0
    payload = build_payload()
    write_evidence(payload, args.out)
    print(f"WROTE {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
