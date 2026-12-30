"""Adversarial audit of the X184 report-level evidence gate.

The audited gate compares only three report fields.  This module replays that
predicate, applies predeclared semantic mutations, and provides a fail-closed
whole-report validator.  No solver or remote job is used.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
TARGET_REPORT = DOC_DIR / "X184_x114_evidence_audit.json"
TARGET_TOOL = REPO_ROOT / "tools" / "suboff_accuracy" / "x184_x114_evidence_audit.py"
REPORT_PATH = DOC_DIR / "X192_x184_report_audit.json"
MARKDOWN_PATH = DOC_DIR / "X192_x184_report_audit.md"
CLI_REPLAY_PATH = DOC_DIR / "X192_old_gate_cli_replay.json"
SCHEMA = "suboff-accuracy-x192-x184-report-audit/v1"
EXPECTED_REPORT_SHA256 = "89d9f8eb2a961946dfe954cd4830471491c77a566e732346e156d62de43df76d"
EXPECTED_TOOL_SHA256 = "9c9b6b766859b4babc069cb15b83190df7bb2acd4bafcc7fca69ad09d57152c1"
EXPECTED_SEMANTIC_SHA256 = "c045684f4b7ed07e020d8b60578fc52eb35ed18959ea90d4c32ce3849f677207"
EXPECTED_TOP_LEVEL_KEYS = {
    "schema", "generated_at", "target", "scope", "independent_recomputation",
    "mutation_campaign", "legal_controls", "summary", "findings", "limitations",
    "status",
}
OLD_CHECK_KEYS = ("mutation_campaign", "legal_controls", "summary")
MUTATION_NAMES = (
    "target_commit_rebound",
    "target_evidence_sha_zeroed",
    "identity_errors_added",
    "independent_max_error_zeroed",
    "per_run_stationarity_flipped",
    "finding_severity_downgraded",
    "finding_removed",
    "limitation_removed",
    "scope_solver_runs_overclaim",
    "status_validated_overclaim",
    "extra_top_level_validated_flag",
    "generated_at_removed",
)
EXPECTED_FINDING_IDS = ["X184-F1", "X184-F2", "X184-F3", "X184-F4", "X184-F5"]
EXPECTED_SEVERITIES = ["high", "high", "high", "medium", "medium"]


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def strict_json_loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_strict_object, parse_constant=_reject_constant)


def load_json_strict(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _normalize_numbers(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite number in semantic payload")
        return int(value) if value.is_integer() else value
    if isinstance(value, dict):
        return {key: _normalize_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_numbers(item) for item in value]
    return value


def semantic_payload(report: dict[str, Any]) -> dict[str, Any]:
    return _normalize_numbers({key: value for key, value in report.items() if key != "generated_at"})


def semantic_digest(report: dict[str, Any]) -> str:
    payload = json.dumps(
        semantic_payload(report), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _valid_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == datetime.timedelta(0)


def _load_target_module() -> Any:
    spec = importlib.util.spec_from_file_location("_x192_x184_target", TARGET_TOOL)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load X184 audit module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def old_check_errors(stored: Any, fresh: dict[str, Any]) -> list[str]:
    """Replay the exact predicate used by X184 ``--check``."""
    if not isinstance(stored, dict):
        return ["stored report: expected object"]
    errors: list[str] = []
    if stored.get("schema") != fresh.get("schema"):
        errors.append("schema: mismatch")
    for key in OLD_CHECK_KEYS:
        if stored.get(key) != fresh.get(key):
            errors.append(f"{key}: mismatch")
    return errors


def _first_difference(actual: Any, expected: Any, path: str = "report") -> str | None:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return None if actual is expected else f"{path}: boolean mismatch"
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if not (math.isfinite(float(actual)) and math.isfinite(float(expected))):
            return f"{path}: non-finite number"
        return None if float(actual) == float(expected) else f"{path}: numeric mismatch"
    if type(actual) is not type(expected):
        return f"{path}: type mismatch"
    if isinstance(actual, dict):
        if set(actual) != set(expected):
            return f"{path}: key set mismatch"
        for key in expected:
            difference = _first_difference(actual[key], expected[key], f"{path}.{key}")
            if difference:
                return difference
        return None
    if isinstance(actual, list):
        if len(actual) != len(expected):
            return f"{path}: length mismatch"
        for index, (left, right) in enumerate(zip(actual, expected)):
            difference = _first_difference(left, right, f"{path}[{index}]")
            if difference:
                return difference
        return None
    return None if actual == expected else f"{path}: value mismatch"


def validate_strict(report: Any, canonical: dict[str, Any]) -> list[str]:
    if not isinstance(report, dict):
        return ["report: expected object"]
    errors: list[str] = []
    if set(report) != EXPECTED_TOP_LEVEL_KEYS:
        errors.append("report: top-level key set mismatch")
    if report.get("schema") != SCHEMA.replace("x192-x184-report-audit", "x184-x114-evidence-audit"):
        errors.append("schema: unexpected value")
    if not _valid_utc_timestamp(report.get("generated_at")):
        errors.append("generated_at: valid UTC timestamp required")
    try:
        digest = semantic_digest(report)
    except (TypeError, ValueError) as exc:
        errors.append(f"semantic payload: invalid ({type(exc).__name__})")
    else:
        if digest != EXPECTED_SEMANTIC_SHA256:
            difference = _first_difference(semantic_payload(report), semantic_payload(canonical))
            errors.append(f"semantic digest mismatch: {difference or 'payload differs'}")
    return errors


def validate_audit_report(stored: Any, fresh: dict[str, Any]) -> list[str]:
    """Validate a stored X192 audit report against a fresh deterministic replay."""
    if not isinstance(stored, dict):
        return ["report: expected object"]
    errors: list[str] = []
    if set(stored) != set(fresh):
        errors.append("report: top-level key set mismatch")
    if stored.get("schema") != SCHEMA:
        errors.append("schema: unexpected value")
    if not _valid_utc_timestamp(stored.get("generated_at")):
        errors.append("generated_at: valid UTC timestamp required")
    try:
        if semantic_digest(stored) != semantic_digest(fresh):
            difference = _first_difference(semantic_payload(stored), semantic_payload(fresh))
            errors.append(f"semantic digest mismatch: {difference or 'payload differs'}")
    except (TypeError, ValueError) as exc:
        errors.append(f"semantic payload: invalid ({type(exc).__name__})")
    return errors


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(item) for key, item in reversed(list(value.items()))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _integral_floats_to_ints(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _integral_floats_to_ints(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_integral_floats_to_ints(item) for item in value]
    return value


def legal_controls(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    refreshed = copy.deepcopy(report)
    refreshed["generated_at"] = "2026-12-31T00:00:00+00:00"
    return {
        "canonical": copy.deepcopy(report),
        "mapping_order_only": _reverse_mapping_order(report),
        "integral_number_format_only": _integral_floats_to_ints(report),
        "generated_at_refresh": refreshed,
    }


def apply_mutation(report: dict[str, Any], name: str) -> dict[str, Any]:
    out = copy.deepcopy(report)
    if name == "target_commit_rebound":
        out["target"]["target_commit"] = "0" * 12
    elif name == "target_evidence_sha_zeroed":
        out["target"]["target_evidence_sha256"] = "0" * 64
    elif name == "identity_errors_added":
        out["target"]["identity_errors"].append("injected identity failure")
    elif name == "independent_max_error_zeroed":
        out["independent_recomputation"]["max_relative_or_scaled_error"] = 0.0
    elif name == "per_run_stationarity_flipped":
        out["independent_recomputation"]["per_run"]["L40_Re1e3"]["stationarity_exact"] = False
    elif name == "finding_severity_downgraded":
        out["findings"][0]["severity"] = "low"
    elif name == "finding_removed":
        out["findings"].pop(0)
    elif name == "limitation_removed":
        out["limitations"].pop()
    elif name == "scope_solver_runs_overclaim":
        out["scope"]["solver_runs"] = 6
    elif name == "status_validated_overclaim":
        out["status"] = "validated"
    elif name == "extra_top_level_validated_flag":
        out["engineering_acceptance"] = "PASS"
    elif name == "generated_at_removed":
        out.pop("generated_at")
    else:
        raise KeyError(name)
    return out


def _git_show(relative: str) -> bytes:
    return subprocess.check_output(["git", "show", f"9cc31341f678:{relative}"], cwd=REPO_ROOT)


def independent_checks(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if _sha256_bytes(TARGET_REPORT.read_bytes()) != EXPECTED_REPORT_SHA256:
        errors.append("committed X184 report hash mismatch")
    if _sha256_bytes(TARGET_TOOL.read_bytes()) != EXPECTED_TOOL_SHA256:
        errors.append("X184 tool hash mismatch")
    target = report.get("target", {})
    if target.get("target_commit") != "9cc31341f678":
        errors.append("target commit mismatch")
    for key, relative in (
        ("target_tool", "tools/suboff_accuracy/x114_x10_normalization_audit.py"),
        ("target_evidence", "docs/suboff_accuracy/X114_x10_normalization_audit.json"),
    ):
        if target.get(key) != relative:
            errors.append(f"{key} path mismatch")
        elif _sha256_bytes(_git_show(relative)) != target.get(f"{key}_sha256"):
            errors.append(f"{key} snapshot hash mismatch")
    if target.get("identity_errors") != []:
        errors.append("target identity errors not empty")
    campaign = report.get("mutation_campaign", [])
    controls = report.get("legal_controls", {})
    summary = report.get("summary", {})
    if len(campaign) != 16:
        errors.append("mutation campaign length mismatch")
    if sum(bool(item.get("old_accepted")) for item in campaign) != summary.get("old_false_accepts"):
        errors.append("old false-accept count mismatch")
    if sum(bool(item.get("strict_rejected")) for item in campaign) != summary.get("strict_rejects"):
        errors.append("strict rejection count mismatch")
    if len(controls) != 4 or not all(item.get("accepted") is True for item in controls.values()):
        errors.append("legal control results mismatch")
    if summary.get("legal_accepts") != 4:
        errors.append("legal control count mismatch")
    independent = report.get("independent_recomputation", {})
    if independent.get("max_relative_or_scaled_error") != summary.get("max_independent_error"):
        errors.append("independent error summary mismatch")
    if float(independent.get("max_relative_or_scaled_error", math.inf)) > 1.0e-12:
        errors.append("independent error exceeds tolerance")
    if [item.get("id") for item in report.get("findings", [])] != EXPECTED_FINDING_IDS:
        errors.append("finding id sequence mismatch")
    if [item.get("severity") for item in report.get("findings", [])] != EXPECTED_SEVERITIES:
        errors.append("finding severity sequence mismatch")
    if report.get("status") != "pending_independent_review":
        errors.append("status overclaim or mismatch")
    return {"errors": errors, "passed": not errors}


def max_absolute_difference(actual: Any, expected: Any) -> float:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return 0.0 if actual is expected else math.inf
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected))
    if type(actual) is not type(expected):
        return math.inf
    if isinstance(actual, dict):
        if set(actual) != set(expected):
            return math.inf
        return max((max_absolute_difference(actual[key], expected[key]) for key in expected), default=0.0)
    if isinstance(actual, list):
        if len(actual) != len(expected):
            return math.inf
        return max((max_absolute_difference(left, right) for left, right in zip(actual, expected)), default=0.0)
    return 0.0 if actual == expected else math.inf


def run_audit() -> dict[str, Any]:
    report_bytes = TARGET_REPORT.read_bytes()
    canonical = strict_json_loads(report_bytes.decode("utf-8"))
    target_module = _load_target_module()
    fresh = target_module.run_audit()
    replay_error = max_absolute_difference(semantic_payload(canonical), semantic_payload(fresh))
    checks = independent_checks(canonical)
    mutation_results: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        mutated = apply_mutation(canonical, name)
        old_errors = old_check_errors(mutated, fresh)
        strict_errors = validate_strict(mutated, canonical)
        mutation_results.append({
            "name": name,
            "old_accepted": not old_errors,
            "old_errors": old_errors,
            "strict_rejected": bool(strict_errors),
            "strict_errors": strict_errors,
        })
    controls: dict[str, Any] = {}
    for name, candidate in legal_controls(canonical).items():
        errors = validate_strict(candidate, canonical)
        controls[name] = {"accepted": not errors, "errors": errors}
    old_false_accepts = sum(item["old_accepted"] for item in mutation_results)
    strict_rejects = sum(item["strict_rejected"] for item in mutation_results)
    legal_accepts = sum(item["accepted"] for item in controls.values())
    verdict = "X184_REPORT_GATE_FAIL_OPEN_CONFIRMED" if (
        old_false_accepts == len(MUTATION_NAMES)
        and strict_rejects == len(MUTATION_NAMES)
        and legal_accepts == len(controls)
        and replay_error <= 1.0e-12
        and checks["passed"]
    ) else "HYPOTHESIS_FALSIFIED_OR_INCONCLUSIVE"
    return {
        "schema": SCHEMA,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "target": {
            "report": "docs/suboff_accuracy/X184_x114_evidence_audit.json",
            "report_sha256": _sha256_bytes(report_bytes),
            "tool": "tools/suboff_accuracy/x184_x114_evidence_audit.py",
            "tool_sha256": _sha256_bytes(TARGET_TOOL.read_bytes()),
            "semantic_sha256": semantic_digest(canonical),
            "old_check_keys": list(OLD_CHECK_KEYS),
        },
        "scope": {
            "solver_runs": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_accuracy_claim": False,
            "valid_ct_claim": False,
            "independence": "independent report-gate reimplementation; target solver not rerun",
        },
        "independent_checks": checks,
        "replay_max_absolute_difference": replay_error,
        "mutation_campaign": mutation_results,
        "legal_controls": controls,
        "summary": {
            "n_mutations": len(MUTATION_NAMES),
            "old_false_accepts": old_false_accepts,
            "strict_rejects": strict_rejects,
            "n_legal_controls": len(controls),
            "legal_accepts": legal_accepts,
            "replay_max_absolute_difference": replay_error,
            "verdict": verdict,
        },
        "findings": [
            {
                "id": "X192-F1",
                "severity": "high",
                "title": "Target identity and independent recomputation are not checked",
                "evidence": "X184 --check ignores target and independent_recomputation; commit/hash/identity-error/error-metric mutations are accepted.",
            },
            {
                "id": "X192-F2",
                "severity": "high",
                "title": "Findings, limitations, scope and status are not checked",
                "evidence": "Defect severity/removal, limitation removal, solver-run overclaim and validated-status mutations are accepted.",
            },
            {
                "id": "X192-F3",
                "severity": "medium",
                "title": "Report timestamp is neither required nor validated",
                "evidence": "Removing generated_at is accepted because the old predicate never reads it.",
            },
            {
                "id": "X192-F4",
                "severity": "medium",
                "title": "Top-level schema is open to arbitrary claim metadata",
                "evidence": "An extra engineering_acceptance=PASS field is accepted; the strict gate enforces the exact key set.",
            },
        ],
        "limitations": [
            "No solver or remote job was run; this audit challenges report integrity only.",
            "The old predicate is replayed exactly from the X184 --check implementation; the strict gate is a new independent proposal.",
            "Physical C_T accuracy against the experimental anchor is not evaluated.",
            "Engineering acceptance remains pending independent review by a different model family.",
        ],
        "status": "pending_independent_review",
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    summary = report["summary"]
    lines = [
        "# X192 — adversarial audit of the X184 report evidence gate",
        "",
        "## 1. Case and frozen criteria",
        "",
        "Target: the X184 audit report and its `--check` predicate. The predeclared question is whether semantic report fields outside three compared keys can be changed while the gate still passes. No solver run is performed.",
        "",
        "## 2. Method",
        "",
        "The exact old predicate is replayed against a fresh X184 audit. Twelve single-field mutations are applied. An independent strict validator requires the exact top-level schema, a valid UTC timestamp, and a frozen whole-report semantic digest; mapping order, integral-number formatting and timestamp refresh are legal controls.",
        "",
        "## 3. Results",
        "",
        f"X184 falsely accepted **{summary['old_false_accepts']}/{summary['n_mutations']}** mutations. The strict gate rejected **{summary['strict_rejects']}/{summary['n_mutations']}** and accepted **{summary['legal_accepts']}/{summary['n_legal_controls']}** legal controls. Replay maximum absolute difference: **{summary['replay_max_absolute_difference']:.3e}**. Verdict: **{summary['verdict']}**.",
        "",
    ]
    if CLI_REPLAY_PATH.exists():
        cli_replay = load_json_strict(CLI_REPLAY_PATH)
        cli_summary = cli_replay["summary"]
        lines.append(
            f"Actual X184 CLI replay accepted **{cli_summary['accepted']}/{cli_summary['n_mutations']}** mutated reports; raw exit codes are in `X192_old_gate_cli_replay.json`."
        )
        lines.append("")
    lines.extend([
        "| mutation | X184 accepted | strict rejected | first strict error |",
        "|---|---:|---:|---|",
    ])
    for item in report["mutation_campaign"]:
        lines.append(
            f"| {item['name']} | {'yes' if item['old_accepted'] else 'no'} | "
            f"{'yes' if item['strict_rejected'] else 'no'} | {item['strict_errors'][0] if item['strict_errors'] else 'none'} |"
        )
    lines.extend(["", "### Severity-ranked findings", ""])
    for finding in report["findings"]:
        lines.append(f"- **{finding['severity'].upper()} {finding['id']} — {finding['title']}**: {finding['evidence']}")
    lines.extend([
        "",
        "## 4. Interpretation and limitations",
        "",
        "The X184 report gate authenticates only its mutation campaign, legal controls and summary. It does not authenticate the target identity, independent recomputation, findings, limitations, scope, status, timestamp or top-level schema. The strict proposal binds the complete semantic report while allowing only representation-order, integral-number and timestamp-refresh changes.",
        "",
        "## 5. Error judgment",
        "",
        f"Replay maximum absolute difference is {summary['replay_max_absolute_difference']:.3e}, below the predeclared 1e-12 threshold. Physical C_T error against the experimental anchor is **not evaluated** because no solver was run. The answer to whether C_T is within 3% is therefore **not evaluated**, not passed.",
        "",
        "## 6. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=. python3 tools/suboff_accuracy/x192_x184_report_audit.py --run",
        "PYTHONPATH=. python3 tools/suboff_accuracy/x192_x184_report_audit.py --check",
        "PYTHONPATH=. pytest -q tools/suboff_accuracy/x192_test_x184_report_audit.py",
        "```",
        "",
        "Status: pending independent review. This audit does not replace engineering acceptance.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    parser.add_argument("--markdown", type=Path, default=MARKDOWN_PATH)
    args = parser.parse_args(argv)
    if args.run:
        report = run_audit()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_markdown(report, args.markdown)
        print(json.dumps({"mode": "run", "summary": report["summary"]}, ensure_ascii=False))
        return 0 if report["summary"]["verdict"] == "X184_REPORT_GATE_FAIL_OPEN_CONFIRMED" else 1
    stored = load_json_strict(args.output)
    fresh = run_audit()
    errors = validate_audit_report(stored, fresh)
    ok = not errors
    print(json.dumps({"mode": "check", "pass": ok, "errors": errors, "summary": fresh["summary"]}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
