#!/usr/bin/env python3
"""Audit X95 stationarity boundaries without losing exact rational information.

The unchanged X95 gate accepts numbers.Real values, then normalizes them to
float before applying the frozen thresholds.  This module reproduces the
resulting boundary false passes, supplies an exact rational reference gate,
and binds the audit to a mutation-tested evidence artifact.  It runs no solver
and requests no remote compute.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import numbers
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
X95_SOURCE = "tools/suboff_accuracy/x95_x02_stationarity_contract.py"
X95_TEST = "tools/suboff_accuracy/x95_test_x02_stationarity_contract.py"
X95_EVIDENCE = "docs/suboff_accuracy/X95_x02_stationarity_contract.md"
PREREG = "docs/suboff_accuracy/X101_prereg.json"
DEFAULT_OUT = "docs/suboff_accuracy/X101_x95_exact_boundary_audit.md"
DEFAULT_JSON = "docs/suboff_accuracy/X101_x95_exact_boundary_audit.json"
PAYLOAD_BEGIN = "<!-- X101_PAYLOAD_BEGIN -->"
PAYLOAD_END = "<!-- X101_PAYLOAD_END -->"
SCHEMA = "suboff-accuracy-x101-x95-exact-boundary/v1"

STEADY = "定常"
NOT_STEADY = "未定常"
WITHHELD = "WITHHELD"
INVALID = "INVALID"
EPSILON = Fraction(1, 10**30)

THRESHOLDS: dict[str, dict[str, Any]] = {
    "warmup_flow_through": {
        "threshold": Fraction(2),
        "direction": "min",
        "minimum": Fraction(0),
        "maximum": None,
        "label": "2",
    },
    "sample_fraction": {
        "threshold": Fraction(1, 5),
        "direction": "min",
        "minimum": Fraction(0),
        "maximum": Fraction(1),
        "label": "1/5",
    },
    "half_mean_drift_pct": {
        "threshold": Fraction(2),
        "direction": "max",
        "minimum": Fraction(0),
        "maximum": None,
        "label": "2",
    },
    "linear_trend_pct": {
        "threshold": Fraction(1),
        "direction": "max",
        "minimum": Fraction(0),
        "maximum": None,
        "label": "1",
    },
    "ci95_pct": {
        "threshold": Fraction(1),
        "direction": "max",
        "minimum": Fraction(0),
        "maximum": None,
        "label": "1",
    },
}


def _sha256(path: str | Path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def _load_x95() -> Any:
    path = ROOT / X95_SOURCE
    spec = importlib.util.spec_from_file_location("_x101_x95_target", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X95 source")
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
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"__type__": type(value).__name__, "__repr__": repr(value)}


def _exact_value(value: Any) -> tuple[Fraction | None, str | None]:
    """Return an exact Fraction or a fail-closed validation reason."""
    if isinstance(value, bool):
        return None, "not_real"
    if isinstance(value, numbers.Rational):
        return Fraction(value), None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None, "nonfinite"
        return Fraction.from_float(value), None
    return None, "not_exactly_representable"


def assess_stationarity_exact(
    *,
    warmup_flow_through: Any,
    sample_fraction: Any,
    half_mean_drift_pct: Any,
    linear_trend_pct: Any,
    ci95_pct: Any,
) -> dict[str, Any]:
    """Apply the frozen stationarity contract using exact numeric comparisons."""
    supplied = {
        "warmup_flow_through": warmup_flow_through,
        "sample_fraction": sample_fraction,
        "half_mean_drift_pct": half_mean_drift_pct,
        "linear_trend_pct": linear_trend_pct,
        "ci95_pct": ci95_pct,
    }
    normalized: dict[str, str | None] = {}
    invalid: dict[str, str] = {}
    missing: list[str] = []
    failed: list[str] = []

    for name, value in supplied.items():
        rule = THRESHOLDS[name]
        if value is None:
            normalized[name] = None
            missing.append(name)
            continue
        number, reason = _exact_value(value)
        if reason is not None or number is None:
            normalized[name] = None
            invalid[name] = reason or "invalid"
            continue
        minimum = rule["minimum"]
        maximum = rule["maximum"]
        if number < minimum or (maximum is not None and number > maximum):
            normalized[name] = None
            invalid[name] = "out_of_domain"
            continue
        normalized[name] = str(number)
        threshold = rule["threshold"]
        if rule["direction"] == "min" and number < threshold:
            failed.append(f"{name}<{rule['label']}")
        elif rule["direction"] == "max" and number > threshold:
            failed.append(f"{name}>{rule['label']}")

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
        "thresholds": {name: rule["label"] for name, rule in THRESHOLDS.items()},
    }


def _base_inputs() -> dict[str, Fraction]:
    return {
        "warmup_flow_through": Fraction(2),
        "sample_fraction": Fraction(1, 2),
        "half_mean_drift_pct": Fraction(0),
        "linear_trend_pct": Fraction(0),
        "ci95_pct": Fraction(0),
    }


def boundary_cases() -> list[dict[str, Any]]:
    """Five one-sided perturbations that collapse to the threshold as floats."""
    perturbations = {
        "warmup_flow_through": Fraction(2) - EPSILON,
        "sample_fraction": Fraction(1, 5) - EPSILON,
        "half_mean_drift_pct": Fraction(2) + EPSILON,
        "linear_trend_pct": Fraction(1) + EPSILON,
        "ci95_pct": Fraction(1) + EPSILON,
    }
    cases: list[dict[str, Any]] = []
    for name, value in perturbations.items():
        inputs = _base_inputs()
        inputs[name] = value
        rule = THRESHOLDS[name]
        cases.append(
            {
                "id": f"below_{name}" if rule["direction"] == "min" else f"above_{name}",
                "metric": name,
                "direction": rule["direction"],
                "threshold": rule["label"],
                "exact_value": str(value),
                "float_value": float(value),
                "float_threshold": float(rule["threshold"]),
                "inputs": inputs,
            }
        )
    return cases


def exact_legal_controls() -> list[dict[str, Any]]:
    inside = {
        "warmup_flow_through": Fraction(2) + EPSILON,
        "sample_fraction": Fraction(1, 5) + EPSILON,
        "half_mean_drift_pct": Fraction(2) - EPSILON,
        "linear_trend_pct": Fraction(1) - EPSILON,
        "ci95_pct": Fraction(1) - EPSILON,
    }
    return [
        {"id": "exact_thresholds", "expected": STEADY, "inputs": _base_inputs() | {"sample_fraction": Fraction(1, 5)}},
        {"id": "all_just_inside", "expected": STEADY, "inputs": inside},
        {"id": "warmup_below", "expected": NOT_STEADY, "inputs": _base_inputs() | {"warmup_flow_through": Fraction(2) - EPSILON}},
        {"id": "sample_below", "expected": NOT_STEADY, "inputs": _base_inputs() | {"sample_fraction": Fraction(1, 5) - EPSILON}},
        {"id": "drift_above", "expected": NOT_STEADY, "inputs": _base_inputs() | {"half_mean_drift_pct": Fraction(2) + EPSILON}},
        {"id": "trend_above", "expected": NOT_STEADY, "inputs": _base_inputs() | {"linear_trend_pct": Fraction(1) + EPSILON}},
        {"id": "ci_above", "expected": NOT_STEADY, "inputs": _base_inputs() | {"ci95_pct": Fraction(1) + EPSILON}},
    ]


def _audit_boundaries(x95: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for case in boundary_cases():
        x95_result = x95.assess_stationarity_strict(**case["inputs"])
        exact_result = assess_stationarity_exact(**case["inputs"])
        rows.append(
            {
                "id": case["id"],
                "metric": case["metric"],
                "direction": case["direction"],
                "threshold": case["threshold"],
                "exact_value": case["exact_value"],
                "float_value": case["float_value"],
                "float_threshold": case["float_threshold"],
                "float_collapsed_to_threshold": case["float_value"] == case["float_threshold"],
                "x95_status": x95_result["status"],
                "x95_normalized_value": x95_result["values"][case["metric"]],
                "x95_false_steady": x95_result["status"] == STEADY,
                "exact_status": exact_result["status"],
                "exact_failed_checks": exact_result["failed_checks"],
                "exact_correct": exact_result["status"] == NOT_STEADY,
            }
        )
    return {
        "n_cases": len(rows),
        "n_float_collapsed": sum(row["float_collapsed_to_threshold"] for row in rows),
        "n_x95_false_steady": sum(row["x95_false_steady"] for row in rows),
        "n_exact_corrections": sum(row["exact_correct"] for row in rows),
        "rows": rows,
    }


def _audit_controls(x95: Any) -> dict[str, Any]:
    legal_rows: list[dict[str, Any]] = []
    for case in x95.legal_cases():
        x95_result = x95.assess_stationarity_strict(**case["inputs"])
        exact_result = assess_stationarity_exact(**case["inputs"])
        legal_rows.append(
            {
                "id": case["id"],
                "expected": case["expected"],
                "x95_status": x95_result["status"],
                "exact_status": exact_result["status"],
                "agreement": x95_result["status"] == exact_result["status"] == case["expected"],
            }
        )

    invalid_rows: list[dict[str, Any]] = []
    for case in x95.invalid_cases():
        exact_result = assess_stationarity_exact(**case["inputs"])
        invalid_rows.append(
            {
                "id": case["id"],
                "class": case["class"],
                "inputs": _json_safe(case["inputs"]),
                "exact_status": exact_result["status"],
                "exact_invalid_checks": exact_result["invalid_checks"],
                "rejected": exact_result["status"] == INVALID and exact_result["valid"] is False,
            }
        )

    exact_rows: list[dict[str, Any]] = []
    for case in exact_legal_controls():
        result = assess_stationarity_exact(**case["inputs"])
        exact_rows.append(
            {
                "id": case["id"],
                "expected": case["expected"],
                "exact_status": result["status"],
                "agreement": result["status"] == case["expected"],
            }
        )

    return {
        "x95_legal": {
            "n_cases": len(legal_rows),
            "n_agreements": sum(row["agreement"] for row in legal_rows),
            "rows": legal_rows,
        },
        "x95_invalid": {
            "n_cases": len(invalid_rows),
            "n_rejections": sum(row["rejected"] for row in invalid_rows),
            "rows": invalid_rows,
        },
        "exact_legal": {
            "n_cases": len(exact_rows),
            "n_agreements": sum(row["agreement"] for row in exact_rows),
            "rows": exact_rows,
        },
    }


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(payload: dict[str, Any]) -> str:
    boundary = payload["boundary_audit"]
    controls = payload["control_replay"]
    mutations = payload.get("mutation_audit")
    lines = [
        "# X101 - X95 exact-rational stationarity boundary audit",
        "",
        "## Scope and method",
        "",
        "X101 calls the unchanged X95 gate and an exact rational reference gate on five one-sided 1e-30 perturbations of the frozen stationarity thresholds. It also replays the 20 X95 legal controls, 20 X95 invalid controls, and seven exact rational controls. No solver step or remote job is run.",
        "",
        "## Boundary results",
        "",
        f"- Float collapsed to threshold: **{boundary['n_float_collapsed']}/{boundary['n_cases']}**.",
        f"- X95 false steady: **{boundary['n_x95_false_steady']}/{boundary['n_cases']}**.",
        f"- Exact corrections: **{boundary['n_exact_corrections']}/{boundary['n_cases']}**.",
        "",
        "| case | exact value | threshold | X95 float | X95 | exact |",
        "|---|---|---:|---:|---|---|",
    ]
    for row in boundary["rows"]:
        lines.append(
            f"| {row['id']} | {row['exact_value']} | {row['threshold']} | {row['x95_normalized_value']} | {row['x95_status']} | {row['exact_status']} |"
        )
    lines += [
        "",
        "## Control replay",
        "",
        f"- X95 legal controls unchanged: **{controls['x95_legal']['n_agreements']}/{controls['x95_legal']['n_cases']}**.",
        f"- X95 invalid controls rejected: **{controls['x95_invalid']['n_rejections']}/{controls['x95_invalid']['n_cases']}**.",
        f"- Exact legal controls: **{controls['exact_legal']['n_agreements']}/{controls['exact_legal']['n_cases']}**.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in payload["findings"]:
        lines += [
            f"### {finding['id']} - {finding['severity']}: {finding['title']}",
            "",
            f"- Evidence: {finding['evidence']}",
            f"- Affected scope: {finding['affected_scope']}",
            f"- Remediation: {finding['remediation']}",
            "",
        ]
    if mutations is not None:
        lines += [
            "## Evidence mutation gate",
            "",
            f"- Predeclared mutations rejected: **{mutations['n_rejected']}/{mutations['n_cases']}**; accepted: **{mutations['n_accepted']}**; crashes: **{mutations['n_crashes']}**.",
            "",
        ]
    lines += [
        "## Interpretation and limits",
        "",
        "- The defect is numeric boundary semantics, not a new physical C_T result.",
        "- The exact gate supports integers, Fraction values, and finite built-in floats. Other real implementations are rejected rather than silently rounded.",
        "- No force history, stationarity time series, grid study, or experimental comparison is recomputed.",
        "- Same-executor limitation: independent review remains pending.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src:. python3 tools/suboff_accuracy/x101_x95_exact_boundary_audit.py --check",
        "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x101_test_x95_exact_boundary_audit.py",
        "```",
        "",
        f"Disposition: **{payload['disposition']}**.",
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


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON token: {value}")


def _extract_payload(text: str) -> dict[str, Any]:
    if text.count(PAYLOAD_BEGIN) != 1 or text.count(PAYLOAD_END) != 1:
        raise ValueError("payload markers are missing or duplicated")
    body = text.split(PAYLOAD_BEGIN, 1)[1].split(PAYLOAD_END, 1)[0]
    lines = body.strip("\n").splitlines()
    if len(lines) < 3 or lines[0] != "```json" or lines[-1] != "```":
        raise ValueError("payload JSON fence is malformed")
    payload = json.loads(
        "\n".join(lines[1:-1]),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )
    if not isinstance(payload, dict):
        raise ValueError("payload root is not an object")
    return payload


def _replace_payload_json(text: str, payload_text: str) -> str:
    before, rest = text.split(PAYLOAD_BEGIN, 1)
    _, after = rest.split(PAYLOAD_END, 1)
    return before + PAYLOAD_BEGIN + "\n```json\n" + payload_text.rstrip("\n") + "\n```\n" + PAYLOAD_END + after


def _check_text(text: str, expected: dict[str, Any]) -> bool:
    try:
        actual = _extract_payload(text)
        return actual == expected and text == render_markdown(expected)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _payload_mutations(core: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    def changed(mutator: Any) -> dict[str, Any]:
        payload = copy.deepcopy(core)
        mutator(payload)
        return payload

    yield "x95_status", "boundary_result", changed(lambda p: p["boundary_audit"]["rows"][0].__setitem__("x95_status", NOT_STEADY))
    yield "exact_status", "boundary_result", changed(lambda p: p["boundary_audit"]["rows"][0].__setitem__("exact_status", STEADY))
    yield "exact_input", "boundary_input", changed(lambda p: p["boundary_audit"]["rows"][0].__setitem__("exact_value", "2"))
    yield "threshold_direction", "threshold", changed(lambda p: p["boundary_audit"]["rows"][0].__setitem__("direction", "max"))
    yield "summary_count", "summary", changed(lambda p: p["summary"].__setitem__("n_x95_false_steady", 4))
    yield "source_hash", "source_binding", changed(lambda p: p["reviewed"].__setitem__("x95_source_sha256", "0" * 64))
    yield "schema", "schema", changed(lambda p: p.__setitem__("schema", "wrong-schema"))
    yield "legal_row_removed", "control_replay", changed(lambda p: p["control_replay"]["x95_legal"]["rows"].pop())
    yield "legal_expected", "control_replay", changed(lambda p: p["control_replay"]["x95_legal"]["rows"][0].__setitem__("expected", NOT_STEADY))
    yield "disposition", "disposition", changed(lambda p: p.__setitem__("disposition", "approved"))
    yield "finding_severity", "finding", changed(lambda p: p["findings"][0].__setitem__("severity", "LOW"))
    yield "invalid_rejection", "invalid_control", changed(lambda p: p["control_replay"]["x95_invalid"]["rows"][0].__setitem__("rejected", False))
    yield "mutation_plan", "mutation_contract", changed(lambda p: p["mutation_plan"].pop())


def run_mutation_campaign(core: dict[str, Any]) -> dict[str, Any]:
    base = render_markdown(core)
    rows: list[dict[str, Any]] = []
    crashes = 0

    def check_payload(payload: dict[str, Any]) -> tuple[bool, str | None]:
        nonlocal crashes
        try:
            return not _check_text(render_markdown(payload), core), None
        except Exception as exc:  # record audit-harness failures instead of hiding them
            crashes += 1
            return False, type(exc).__name__

    for mutation_id, mutation_class, payload in _payload_mutations(core):
        rejected, crash = check_payload(payload)
        rows.append({"id": mutation_id, "class": mutation_class, "rejected": rejected, "crash": crash})

    text_mutations = [
        ("missing_marker", "marker", base.replace(PAYLOAD_BEGIN, "", 1)),
        ("duplicate_marker", "marker", base + "\n" + PAYLOAD_BEGIN + "\n"),
        ("broken_fence", "fence", base.replace("```json", "```", 1)),
        ("markdown_append", "markdown", base + "tampered\n"),
        (
            "duplicate_json_key",
            "json",
            _replace_payload_json(base, '{\n  "schema": "duplicate",\n' + _canonical(core)[2:]),
        ),
        (
            "nonfinite_json",
            "json",
            _replace_payload_json(base, _canonical(core).replace('"n_x95_false_steady": 5', '"n_x95_false_steady": NaN', 1)),
        ),
    ]
    for mutation_id, mutation_class, text in text_mutations:
        try:
            rejected = not _check_text(text, core)
            crash = None
        except Exception as exc:  # record audit-harness failures instead of hiding them
            crashes += 1
            rejected = False
            crash = type(exc).__name__
        rows.append({"id": mutation_id, "class": mutation_class, "rejected": rejected, "crash": crash})

    return {
        "n_cases": len(rows),
        "n_rejected": sum(row["rejected"] for row in rows),
        "n_accepted": sum(not row["rejected"] for row in rows),
        "n_crashes": crashes,
        "rows": rows,
    }


def build_core_payload() -> dict[str, Any]:
    x95 = _load_x95()
    boundary = _audit_boundaries(x95)
    controls = _audit_controls(x95)
    return {
        "schema": SCHEMA,
        "generator_sha256": _sha256(Path(__file__)),
        "reviewed": {
            "x95_source": X95_SOURCE,
            "x95_source_sha256": _sha256(X95_SOURCE),
            "x95_test": X95_TEST,
            "x95_test_sha256": _sha256(X95_TEST),
            "x95_evidence": X95_EVIDENCE,
            "x95_evidence_sha256": _sha256(X95_EVIDENCE),
            "prereg": PREREG,
            "prereg_sha256": _sha256(PREREG),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "kind": "local deterministic numeric-contract audit",
            "independence_limitations": [
                "Same executor and working-tree context; no second-model or external review has been performed.",
                "The exact gate audits numeric boundary semantics only; it does not reconstruct a physical C_T history.",
            ],
        },
        "boundary_audit": boundary,
        "control_replay": controls,
        "mutation_plan": [
            {"id": "x95_status", "class": "boundary_result"},
            {"id": "exact_status", "class": "boundary_result"},
            {"id": "exact_input", "class": "boundary_input"},
            {"id": "threshold_direction", "class": "threshold"},
            {"id": "summary_count", "class": "summary"},
            {"id": "source_hash", "class": "source_binding"},
            {"id": "schema", "class": "schema"},
            {"id": "legal_row_removed", "class": "control_replay"},
            {"id": "legal_expected", "class": "control_replay"},
            {"id": "disposition", "class": "disposition"},
            {"id": "finding_severity", "class": "finding"},
            {"id": "invalid_rejection", "class": "invalid_control"},
            {"id": "mutation_plan", "class": "mutation_contract"},
            {"id": "missing_marker", "class": "marker"},
            {"id": "duplicate_marker", "class": "marker"},
            {"id": "broken_fence", "class": "fence"},
            {"id": "markdown_append", "class": "markdown"},
            {"id": "duplicate_json_key", "class": "json"},
            {"id": "nonfinite_json", "class": "json"},
        ],
        "findings": [
            {
                "id": "X101-F1",
                "severity": "MEDIUM",
                "likelihood": "Deterministic for exact-rational callers; low for ordinary physical diagnostics because the perturbation is far below measurement precision.",
                "title": "Exact rational threshold violations are rounded into false steady passes",
                "evidence": f"boundary_audit: X95 false steady {boundary['n_x95_false_steady']}/{boundary['n_cases']}; exact corrections {boundary['n_exact_corrections']}/{boundary['n_cases']}",
                "affected_scope": "Any caller that supplies Fraction or other exact real diagnostics to the X95 reusable gate, including boundary-value validation and audit tooling.",
                "remediation": "Compare numbers.Rational values directly to exact rational thresholds; if normalization to float is required for display, do it only after the decision.",
            },
            {
                "id": "X101-F2",
                "severity": "LOW",
                "likelihood": "Only affects downstream consumers that treat the X95 flags as a fail-closed eligibility contract for exact-rational inputs.",
                "title": "The valid/stationary flags overstate evidence quality for collapsed boundaries",
                "evidence": "All five X95 boundary rows return status=定常 with valid=true and stationary=true despite an exact out-of-domain value.",
                "affected_scope": "Downstream consumers that use X95 valid/stationary flags as a fail-closed eligibility gate.",
                "remediation": "Use the exact reference gate for eligibility, or restrict the X95 input contract to values whose float normalization is proven not to cross a threshold.",
            },
        ],
        "summary": {
            "n_boundary_cases": boundary["n_cases"],
            "n_float_collapsed": boundary["n_float_collapsed"],
            "n_x95_false_steady": boundary["n_x95_false_steady"],
            "n_exact_corrections": boundary["n_exact_corrections"],
            "n_x95_legal_cases": controls["x95_legal"]["n_cases"],
            "n_x95_legal_agreements": controls["x95_legal"]["n_agreements"],
            "n_x95_invalid_cases": controls["x95_invalid"]["n_cases"],
            "n_x95_invalid_rejections": controls["x95_invalid"]["n_rejections"],
            "n_exact_legal_cases": controls["exact_legal"]["n_cases"],
            "n_exact_legal_agreements": controls["exact_legal"]["n_agreements"],
        },
        "checks_not_run": [
            "No solver step, force computation, C_T history reconstruction, or physical stationarity test.",
            "No grid, wall-model, boundary, convergence, or experimental-reference study.",
            "No remote or accelerated compute; node-hours are zero.",
            "No independent second-model review.",
        ],
        "disposition": "request_changes_to_x95_numeric_boundary_contract; pending_independent_review",
    }


def build_payload() -> dict[str, Any]:
    core = build_core_payload()
    payload = copy.deepcopy(core)
    payload["mutation_audit"] = run_mutation_campaign(core)
    return payload


def write_evidence(payload: dict[str, Any], out: str | Path = DEFAULT_OUT) -> None:
    out_path = ROOT / out
    json_path = out_path.with_suffix(".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_markdown(payload), encoding="utf-8")
    json_path.write_text(_canonical(payload), encoding="utf-8")


def check_evidence(out: str | Path = DEFAULT_OUT) -> bool:
    try:
        out_path = ROOT / out
        expected = build_payload()
        text = out_path.read_text(encoding="utf-8")
        payload = json.loads(
            out_path.with_suffix(".json").read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
        return _check_text(text, expected) and payload == expected
    except (OSError, ValueError, TypeError, KeyError):
        return False


def selftest() -> None:
    payload = build_payload()
    summary = payload["summary"]
    assert summary["n_boundary_cases"] == 5
    assert summary["n_float_collapsed"] == 5
    assert summary["n_x95_false_steady"] == 5
    assert summary["n_exact_corrections"] == 5
    assert summary["n_x95_legal_agreements"] == 20
    assert summary["n_x95_invalid_rejections"] == 20
    assert summary["n_exact_legal_agreements"] == 7
    assert payload["mutation_audit"]["n_cases"] >= 12
    assert payload["mutation_audit"]["n_rejected"] == payload["mutation_audit"]["n_cases"]
    assert payload["mutation_audit"]["n_accepted"] == 0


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
