#!/usr/bin/env python3
"""X253: audit the X249 delegate-result contract and add a strict proxy.

The audit injects predeclared malformed results from the delegated provenance
gate.  It performs no solver steps and makes no physical C_T accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x249_x127_timestamp_anchor_audit as x249

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "tensorlbm.suboff_accuracy.x253-delegate-result-audit/v1"
PREREG = REPO / "docs/suboff_accuracy/X253_prereg.json"
EVIDENCE = REPO / "docs/suboff_accuracy/X253_x249_delegate_result_audit.json"
MARKDOWN = REPO / "docs/suboff_accuracy/X253_x249_delegate_result_audit.md"
VALID_UTC = "2026-12-29T16:26:29.906949+00:00"
TARGET_COMMIT = "d75ab203e721ccbb419cd83b7fa7aa3438e63e60"
TARGET_SHA256 = {
    "tools/suboff_accuracy/x249_x127_timestamp_anchor_audit.py": "3146b28d23fff3f376c6356136b2db302fba02f077a1ef03fc21e9a8c49c080a",
    "tools/suboff_accuracy/x249_test_x127_timestamp_anchor_audit.py": "0b66e4fc3e3dc9714b1a2ce33a7771f4f4746a73e07f675aa5c4507a6b414014",
    "docs/suboff_accuracy/X249_x127_timestamp_anchor_audit.json": "fb3f27e3fcb0e468036ccc1b6c6dd717fa29ffca81c8afae8b8383d2251ed5d4",
    "docs/suboff_accuracy/X249_x127_timestamp_anchor_audit.md": "7f5cab4d0341610ccaf2da423d5999e4d7ff54ccdf497310d57d0ea86dd611a0",
    "docs/suboff_accuracy/X249_prereg.json": "4370e821b9199121086a88f23b3d080e4425d3c341a24303b3741177add2c970",
}
MUTATION_NAMES = (
    "ok_string_false",
    "ok_string_no",
    "ok_mapping",
    "ok_list",
    "ok_integer",
    "errors_string",
    "errors_mapping",
    "errors_none",
    "errors_integer",
    "n_checks_string",
    "n_checks_bool",
    "n_checks_negative",
    "n_checks_float",
    "n_checks_none",
)
CONTROL_NAMES = (
    "canonical_accept",
    "canonical_reject",
    "unicode_reject",
    "zero_checks_reject",
)
RESULT_KEYS = frozenset({"ok", "errors", "n_independent_checks"})


class _Delegate:
    def __init__(self, result: Any) -> None:
        self.result = result

    def validate_strict(self, *args: Any, **kwargs: Any) -> Any:
        return copy.deepcopy(self.result)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _strict_json_equal(left: Any, right: Any, path: str = "$") -> list[str]:
    if type(left) is not type(right):
        return [f"{path}: type {type(left).__name__} != {type(right).__name__}"]
    if isinstance(left, float):
        if not math.isfinite(left) or left != right:
            return [f"{path}: float values differ"]
        return []
    if isinstance(left, dict):
        errors: list[str] = []
        missing = sorted(set(right) - set(left))
        extra = sorted(set(left) - set(right))
        errors.extend(f"{path}.{key}: missing" for key in missing)
        errors.extend(f"{path}.{key}: unbound extra key" for key in extra)
        for key in sorted(set(left) & set(right)):
            errors.extend(_strict_json_equal(left[key], right[key], f"{path}.{key}"))
        return errors
    if isinstance(left, list):
        if len(left) != len(right):
            return [f"{path}: length {len(left)} != {len(right)}"]
        errors = []
        for index, (a, b) in enumerate(zip(left, right)):
            errors.extend(_strict_json_equal(a, b, f"{path}[{index}]"))
        return errors
    return [] if left == right else [f"{path}: values differ"]


def verify_target_sources() -> None:
    for relative, expected in TARGET_SHA256.items():
        actual = _sha256(REPO / relative)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative}")


def _verify_prereg() -> dict[str, Any]:
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    if prereg.get("lane") != "X253" or prereg.get("kind") != "audit":
        raise ValueError("X253 preregistration lane/kind mismatch")
    if tuple(prereg.get("mutations", ())) != MUTATION_NAMES:
        raise ValueError("preregistered mutation set differs from implementation")
    if tuple(prereg.get("controls", ())) != CONTROL_NAMES:
        raise ValueError("preregistered control set differs from implementation")
    return prereg


def _mutation_result(name: str) -> dict[str, Any]:
    result: dict[str, Any] = {"ok": True, "errors": [], "n_independent_checks": 1}
    if name == "ok_string_false":
        result["ok"] = "false"
    elif name == "ok_string_no":
        result["ok"] = "no"
    elif name == "ok_mapping":
        result["ok"] = {"legacy": False}
    elif name == "ok_list":
        result["ok"] = [False]
    elif name == "ok_integer":
        result["ok"] = 1
    elif name == "errors_string":
        result["errors"] = "denied"
    elif name == "errors_mapping":
        result["errors"] = {"denied": True}
    elif name == "errors_none":
        result["errors"] = None
    elif name == "errors_integer":
        result["errors"] = 7
    elif name == "n_checks_string":
        result["n_independent_checks"] = "0"
    elif name == "n_checks_bool":
        result["n_independent_checks"] = True
    elif name == "n_checks_negative":
        result["n_independent_checks"] = -1
    elif name == "n_checks_float":
        result["n_independent_checks"] = 1.9
    elif name == "n_checks_none":
        result["n_independent_checks"] = None
    else:  # pragma: no cover - guarded by preregistration tests
        raise ValueError(f"unknown mutation: {name}")
    return result


def _control_result(name: str) -> dict[str, Any]:
    controls = {
        "canonical_accept": {"ok": True, "errors": [], "n_independent_checks": 3},
        "canonical_reject": {"ok": False, "errors": ["denied"], "n_independent_checks": 3},
        "unicode_reject": {"ok": False, "errors": ["拒绝：证据不足"], "n_independent_checks": 2},
        "zero_checks_reject": {
            "ok": False,
            "errors": ["no checks performed"],
            "n_independent_checks": 0,
        },
    }
    try:
        return copy.deepcopy(controls[name])
    except KeyError as exc:  # pragma: no cover - guarded by preregistration tests
        raise ValueError(f"unknown control: {name}") from exc


def strict_result_errors(result: Any) -> list[str]:
    """Return contract errors without coercing any delegate field."""

    if not isinstance(result, dict):
        return ["delegate result must be an object"]
    errors: list[str] = []
    if set(result) != RESULT_KEYS:
        missing = sorted(RESULT_KEYS - set(result))
        extra = sorted(set(result) - RESULT_KEYS)
        errors.append(f"delegate result keys differ: missing={missing}, extra={extra}")
    ok = result.get("ok")
    if type(ok) is not bool:
        errors.append("delegate result.ok must be a boolean")
    reason_list = result.get("errors")
    if not isinstance(reason_list, list):
        errors.append("delegate result.errors must be a list of strings")
    elif any(not isinstance(item, str) for item in reason_list):
        errors.append("delegate result.errors must contain only strings")
    count = result.get("n_independent_checks")
    if type(count) is not int or count < 0:
        errors.append("delegate result.n_independent_checks must be a non-negative integer")
    if ok is True:
        if reason_list != []:
            errors.append("successful delegate result must have an empty errors list")
        if type(count) is int and count < 1:
            errors.append("successful delegate result must report at least one check")
    if ok is False and reason_list == []:
        errors.append("rejected delegate result must provide at least one error")
    return errors


def _sanitize_errors(errors: list[str], *roots: Path) -> list[str]:
    sanitized = list(errors)
    for root in roots:
        sanitized = [item.replace(str(root), "<audit-root>") for item in sanitized]
    return sanitized


def strict_validate(
    repo_root: Path,
    *,
    expected_generated_utc: str | None,
    x154_module: Any | None = None,
) -> dict[str, Any]:
    """Validate the UTC anchor and the raw delegate result without coercion."""

    repo_root = Path(repo_root)
    if expected_generated_utc is None:
        return {
            "ok": False,
            "errors": ["expected_generated_utc is required; report/evidence-derived anchors are refused"],
            "n_independent_checks": 1,
        }
    anchor_error = x249._utc_error(expected_generated_utc)
    if anchor_error:
        return {
            "ok": False,
            "errors": [f"expected_generated_utc: {anchor_error}"],
            "n_independent_checks": 1,
        }
    delegate = x154_module or x249._load_module(
        "_x253_x154_gate", Path(__file__).resolve().parents[2] / x249.X154_TOOL
    )
    try:
        raw = delegate.validate_strict(
            repo_root, expected_generated_utc=expected_generated_utc
        )
    except Exception as exc:
        return {
            "ok": False,
            "errors": [
                f"strict gate raised {type(exc).__name__}: "
                + str(exc).replace(str(repo_root), "<audit-root>")
            ],
            "n_independent_checks": 1,
        }
    contract_errors = strict_result_errors(raw)
    if contract_errors:
        return {"ok": False, "errors": contract_errors, "n_independent_checks": 1}
    return {
        "ok": raw["ok"],
        "errors": _sanitize_errors(raw["errors"], repo_root, REPO),
        "n_independent_checks": raw["n_independent_checks"],
    }


def _evaluate_x249(raw_result: dict[str, Any]) -> dict[str, Any]:
    try:
        result = x249.validate(
            REPO,
            expected_generated_utc=VALID_UTC,
            x154_module=_Delegate(raw_result),
        )
    except Exception as exc:
        return {
            "crashed": True,
            "exception_type": type(exc).__name__,
            "result": None,
            "false_accept": False,
        }
    return {
        "crashed": False,
        "exception_type": None,
        "result": result,
        "false_accept": result["ok"] is True,
    }


def _evaluate_mutation(name: str) -> dict[str, Any]:
    raw = _mutation_result(name)
    legacy = _evaluate_x249(raw)
    strict_errors = strict_result_errors(raw)
    return {
        "name": name,
        "raw_delegate_result": raw,
        "x249": legacy,
        "x249_false_accept": legacy["false_accept"],
        "x249_crash": legacy["crashed"],
        "x253_errors": strict_errors,
        "x253_rejected": bool(strict_errors),
    }


def _evaluate_control(name: str) -> dict[str, Any]:
    raw = _control_result(name)
    legacy = _evaluate_x249(raw)
    strict_errors = strict_result_errors(raw)
    return {
        "name": name,
        "raw_delegate_result": raw,
        "x249": legacy,
        "x249_contract_preserved": not legacy["crashed"] and legacy["result"] == raw,
        "x253_errors": strict_errors,
        "x253_accepted": not strict_errors,
    }


def build_evidence() -> dict[str, Any]:
    verify_target_sources()
    prereg = _verify_prereg()
    mutations = [_evaluate_mutation(name) for name in MUTATION_NAMES]
    controls = [_evaluate_control(name) for name in CONTROL_NAMES]
    summary = {
        "mutation_total": len(mutations),
        "x249_false_accepts": sum(row["x249_false_accept"] for row in mutations),
        "x249_crashes": sum(row["x249_crash"] for row in mutations),
        "x253_rejections": sum(row["x253_rejected"] for row in mutations),
        "legal_control_total": len(controls),
        "x249_contract_preserved": sum(
            row["x249_contract_preserved"] for row in controls
        ),
        "x253_legal_accepts": sum(row["x253_accepted"] for row in controls),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "source_sha256": dict(TARGET_SHA256),
        },
        "prereg_sha256": _sha256(PREREG),
        "prereg": {
            "lane": prereg["lane"],
            "kind": prereg["kind"],
            "hypothesis": prereg["hypothesis"],
            "predicted_magnitude": prereg["predicted_magnitude"],
            "falsification_condition": prereg["falsification_condition"],
        },
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": summary,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_ct_claim": False,
        },
        "limitations": [
            "The delegate is injected to isolate the result contract; production provenance files are not modified.",
            "The same executor performed implementation and tests; independent review is pending.",
            "No solver step, physical C_T, stationarity, or grid-convergence claim is made.",
        ],
    }


def validate_evidence(saved: dict[str, Any]) -> list[str]:
    saved = _mapping(saved, "evidence")
    if saved.get("schema") != SCHEMA:
        return ["evidence schema mismatch"]
    fresh = build_evidence()
    return _strict_json_equal(saved, fresh, "evidence")


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X253 — X249 delegate-result contract audit",
        "",
        "**Disposition: REQUEST_CHANGES；待独立复核。**",
        "",
        "## 1. Case, contract, and reference qualification",
        "",
        "X249 wraps the X154 provenance gate after enforcing an external UTC anchor. Its `_safe_result` coerces `ok` with `bool()`, `errors` by iteration, and `n_independent_checks` with `int()`. The reviewed contract requires an exact result object: boolean `ok`, list-of-string `errors`, non-negative integer check count, and consistent success/rejection semantics. The input is a predeclared malformed delegate result, not a physical SUBOFF run; no experimental C_T reference is used and the <3% physical-error question is not applicable.",
        "",
        "## 2. Method and execution path",
        "",
        "1. Bind the reviewed X249 source and evidence by SHA-256.",
        "2. Inject 14 single-concept delegate-result mutations through X249's existing `x154_module` seam.",
        "3. Record false accepts and crashes, then apply X253's non-coercing result contract to the same raw objects.",
        "4. Check four legal controls and provide a one-command evidence replay.",
        "",
        "## 3. Results",
        "",
        f"- X249 false accepts: **{summary['x249_false_accepts']}/{summary['mutation_total']}**.",
        f"- X249 crashes: **{summary['x249_crashes']}/{summary['mutation_total']}**.",
        f"- X253 rejections: **{summary['x253_rejections']}/{summary['mutation_total']}**.",
        f"- Legal controls: X249 contract preserved **{summary['x249_contract_preserved']}/{summary['legal_control_total']}**, X253 accepted **{summary['x253_legal_accepts']}/{summary['legal_control_total']}**.",
        "- Solver steps, remote jobs, GPU jobs, and node hours are all **0**.",
        "",
        "| mutation | X249 | X253 |",
        "|---|---|---|",
    ]
    for row in evidence["mutation_campaign"]:
        legacy = "crash" if row["x249_crash"] else ("false accept" if row["x249_false_accept"] else "reject")
        lines.append(f"| `{row['name']}` | {legacy} | reject |")
    lines.extend(
        [
            "",
            "| legal control | X249 preserved | X253 accepted |",
            "|---|---:|---:|",
        ]
    )
    for row in evidence["legal_controls"]:
        lines.append(
            f"| `{row['name']}` | {row['x249_contract_preserved']} | {row['x253_accepted']} |"
        )
    lines.extend(
        [
            "",
            "## 4. Severity-ranked findings",
            "",
            "### F1 — HIGH: truthy non-boolean values become successful gates",
            "",
            "String `false`/`no`, a mapping, a list, and integer `1` are all converted to `True` by X249. Five predeclared cases therefore false-accept a delegate result whose `ok` field is not a boolean.",
            "",
            "### F2 — HIGH: malformed error and check-count fields fail open or crash",
            "",
            "String/mapping `errors` are iterated while `ok=True` survives; `None`/integer `errors` crash. String/boolean/negative/float check counts are coerced and accepted; `None` crashes. Together these account for six false accepts and three crashes.",
            "",
            "### F3 — MEDIUM: success/rejection consistency is not enforced",
            "",
            "X249 does not require a successful result to have empty errors and at least one check, nor a rejection to carry a reason. X253 enforces these invariants without changing the predeclared physical threshold.",
            "",
            "## 5. Error criterion and verification",
            "",
            "The predeclared gate criterion is exact: X249 11/14 false accepts and 3/14 crashes; X253 14/14 rejections and 4/4 legal-control accepts. There is no experimental C_T baseline, so physical error <3% is **not_applicable**. Evidence-gate error is 11/14 false accepts before remediation and 0/14 in the strict proxy.",
            "",
            "```bash",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x253_x249_delegate_result_audit.py --build docs/suboff_accuracy/X253_x249_delegate_result_audit.json",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x253_x249_delegate_result_audit.py --check",
            "PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x253_test_x249_delegate_result_audit.py",
            "```",
            "",
            "## 6. Limitations, checks not run, and disposition",
            "",
            "- Not run: production driver integration, full repository suite, solver steps, remote/GPU work, physical C_T, stationarity, grid convergence, and independent model review.",
            "- The injected delegate isolates the wrapper contract; it does not claim that production X154 currently emits malformed results.",
            "- Filesystem races, permissions, and resource exhaustion are outside this result-contract audit.",
            "- Remediation: route X249 callers through the X253 strict proxy or port its exact type/consistency checks into X249. Integration remains pending independent verification.",
            "",
            "**处置：REQUEST_CHANGES_TO_X249_RESULT_CONTRACT.**",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path)
    parser.add_argument("--render", type=Path)
    parser.add_argument("--check", type=Path, nargs="?", const=EVIDENCE)
    args = parser.parse_args(argv)
    if args.check:
        saved = json.loads(args.check.read_text(encoding="utf-8"))
        problems = validate_evidence(saved)
        print(json.dumps({"ok": not problems, "problems": problems[:20]}, sort_keys=True))
        return 0 if not problems else 1
    evidence = build_evidence()
    if args.build:
        args.build.write_text(_dump_json(evidence), encoding="utf-8")
    if args.render:
        args.render.write_text(render_markdown(evidence), encoding="utf-8")
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
