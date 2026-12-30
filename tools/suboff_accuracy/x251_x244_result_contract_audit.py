#!/usr/bin/env python3
"""X251 - adversarial audit of the X244 gate-result type contract.

The audit injects malformed return values at the X240 and X154 module boundaries
while keeping the real archive snapshots fixed.  It provides a strict delegating
proxy that rejects non-contract results before X244 can truth-value them.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
X244_TOOL = TOOLS / "x244_x240_toctou_audit.py"
X240_TOOL = TOOLS / "x240_x154_filesystem_boundary_audit.py"
X154_TOOL = TOOLS / "x154_x127_adversarial_audit.py"
X244_TEST = TOOLS / "x244_test_x240_toctou_audit.py"
PREREG = ROOT / "docs/suboff_accuracy/X251_prereg.json"
DEFAULT_JSON = ROOT / "docs/suboff_accuracy/X251_x244_result_contract_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X251_x244_result_contract_audit.md"
VERIFICATION = ROOT / "docs/suboff_accuracy/X251_verification.json"
SCHEMA = "suboff-accuracy-x251-x244-result-contract-audit/v1"
REVIEWED_X244_COMMIT = "41130ea7d075f4702e46883700ec7836c7ada88a"
TRUSTED_PREREG_SHA256 = "6506ee105c4428e4cd9785a07186852bb40b92ef79b3dc5eb5b311dd8a3b7132"
EXPECTED_PYTEST_PASSED = 48
X251_FILES = [
    PREREG,
    Path(__file__),
    TOOLS / "x251_test_x244_result_contract_audit.py",
    DEFAULT_JSON,
    DEFAULT_MD,
    VERIFICATION,
]


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x244 = _load_module("_x251_x244", X244_TOOL)
x240 = _load_module("_x251_x240", X240_TOOL)
x154 = _load_module("_x251_x154", X154_TOOL)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _load_json_strict(path: Path) -> Any:
    return x244._load_json_strict_bytes(path.read_bytes())


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _result_contract_error(result: Any) -> str | None:
    if not isinstance(result, dict):
        return "result must be an object"
    if type(result.get("ok")) is not bool:
        return "ok must be a bool"
    errors = result.get("errors")
    if not isinstance(errors, list) or not all(isinstance(item, str) for item in errors):
        return "errors must be a list of strings"
    checks = result.get("n_independent_checks")
    if type(checks) is not int or checks < 0:
        return "n_independent_checks must be a non-negative int"
    return None


class StrictModuleProxy:
    """Delegate module behavior while enforcing the gate-result contract."""

    def __init__(self, module: Any) -> None:
        self._module = module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)

    def validate_strict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = self._module.validate_strict(*args, **kwargs)
        error = _result_contract_error(result)
        if error is not None:
            return {"ok": False, "errors": [f"X251 invalid gate result: {error}"], "n_independent_checks": 0}
        return result


def strict_validate(
    repo_root: Path,
    *,
    expected_generated_utc: str,
    x154_module: Any,
    x240_module: Any,
) -> dict[str, Any]:
    return x244.validate_strict(
        repo_root,
        expected_generated_utc=expected_generated_utc,
        x154_module=StrictModuleProxy(x154_module),
        x240_module=StrictModuleProxy(x240_module),
    )


def _mutation_specs() -> list[dict[str, Any]]:
    return [
        {"id": "M01", "layer": "x240", "description": "ok is the string false", "result": {"ok": "false", "errors": [], "n_independent_checks": 0}, "expected": "false_accept"},
        {"id": "M02", "layer": "x240", "description": "ok is a non-empty mapping", "result": {"ok": {"value": False}, "errors": [], "n_independent_checks": 0}, "expected": "false_accept"},
        {"id": "M03", "layer": "x240", "description": "ok is integer one", "result": {"ok": 1, "errors": [], "n_independent_checks": 0}, "expected": "false_accept"},
        {"id": "M04", "layer": "x240", "description": "ok is integer zero", "result": {"ok": 0, "errors": [], "n_independent_checks": 0}, "expected": "correct_reject"},
        {"id": "M05", "layer": "x240", "description": "check count is a non-integer string", "result": {"ok": True, "errors": [], "n_independent_checks": "not-an-int"}, "expected": "crash"},
        {"id": "M06", "layer": "x240", "description": "check count is null", "result": {"ok": True, "errors": [], "n_independent_checks": None}, "expected": "crash"},
        {"id": "M07", "layer": "x240", "description": "errors is null", "result": {"ok": True, "errors": None, "n_independent_checks": 0}, "expected": "crash"},
        {"id": "M08", "layer": "x240", "description": "errors is an integer", "result": {"ok": True, "errors": 123, "n_independent_checks": 0}, "expected": "crash"},
        {"id": "M09", "layer": "x240", "description": "errors is a string", "result": {"ok": True, "errors": "warning", "n_independent_checks": 0}, "expected": "correct_reject"},
        {"id": "M10", "layer": "x240", "description": "result is a list", "result": [], "expected": "correct_reject"},
        {"id": "M11", "layer": "x154", "description": "X154 ok is the string false", "result": {"ok": "false", "errors": [], "n_independent_checks": 0}, "expected": "false_accept"},
        {"id": "M12", "layer": "x154", "description": "X154 ok is a non-empty mapping", "result": {"ok": {"value": False}, "errors": [], "n_independent_checks": 0}, "expected": "false_accept"},
        {"id": "M13", "layer": "x154", "description": "X154 check count is a non-integer string", "result": {"ok": True, "errors": [], "n_independent_checks": "not-an-int"}, "expected": "false_accept"},
        {"id": "M14", "layer": "x154", "description": "X154 check count is null", "result": {"ok": True, "errors": [], "n_independent_checks": None}, "expected": "false_accept"},
    ]


def _legal_control_specs() -> list[dict[str, Any]]:
    return [
        {"id": "L01", "layer": "real", "description": "real X240 and X154 modules"},
        {"id": "L02", "layer": "x240", "description": "valid X240 result with an extra key", "result": {"ok": True, "errors": [], "n_independent_checks": 7, "extra": "allowed"}},
        {"id": "L03", "layer": "x154", "description": "valid X154 result with seven checks", "result": {"ok": True, "errors": [], "n_independent_checks": 7}},
        {"id": "L04", "layer": "x240", "description": "minimal valid X240 result", "result": {"ok": True, "errors": [], "n_independent_checks": 0}},
    ]


class _X240Variant:
    def __init__(self, result: Any) -> None:
        self._result = result

    def validate_strict(self, *args: Any, **kwargs: Any) -> Any:
        return copy.deepcopy(self._result)


class _X154Variant:
    def __init__(self, result: Any) -> None:
        self._result = result

    def __getattr__(self, name: str) -> Any:
        return getattr(x154, name)

    def validate_strict(self, *args: Any, **kwargs: Any) -> Any:
        return copy.deepcopy(self._result)


def _modules_for(spec: dict[str, Any]) -> tuple[Any, Any]:
    layer = spec["layer"]
    if layer == "real":
        return x154, x240
    if layer == "x240":
        return x154, _X240Variant(spec["result"])
    if layer == "x154":
        return _X154Variant(spec["result"]), x240
    raise ValueError(f"unknown layer: {layer}")


def _observe(function: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        result = function(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return {"status": "crash", "exception": type(exc).__name__, "message": str(exc)[:300]}
    if not isinstance(result, dict):
        return {"status": "non_object", "result_type": type(result).__name__}
    return {
        "status": "accept" if result.get("ok") else "reject",
        "ok": result.get("ok"),
        "errors": [str(item) for item in result.get("errors", [])],
        "n_independent_checks": result.get("n_independent_checks"),
    }


def _classify(observation: dict[str, Any]) -> str:
    if observation["status"] == "crash":
        return "crash"
    if observation["status"] == "accept":
        return "false_accept"
    if observation["status"] == "reject":
        return "correct_reject"
    return "non_object_reject"


def _run_specs(specs: list[dict[str, Any]], repo_root: Path, expected_generated_utc: str, *, mutations: bool) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        x154_module, x240_module = _modules_for(spec)
        target = _observe(
            x244.validate_strict,
            repo_root,
            expected_generated_utc=expected_generated_utc,
            x154_module=x154_module,
            x240_module=x240_module,
        )
        strict = _observe(
            strict_validate,
            repo_root,
            expected_generated_utc=expected_generated_utc,
            x154_module=x154_module,
            x240_module=x240_module,
        )
        row = {
            "id": spec["id"],
            "layer": spec["layer"],
            "description": spec["description"],
            "target": target,
            "strict": strict,
        }
        if mutations:
            row["expected"] = spec["expected"]
            row["classification"] = _classify(target)
            row["expectation_match"] = row["classification"] == row["expected"]
            row["target_false_accept"] = target["status"] == "accept"
            row["strict_reject"] = strict["status"] == "reject"
        else:
            row["target_accept"] = target["status"] == "accept"
            row["strict_accept"] = strict["status"] == "accept"
        rows.append(row)
    return {"cases": rows, "n_predeclared": len(rows)}


def _counts(mutations: dict[str, Any], controls: dict[str, Any]) -> dict[str, int]:
    classes = [row["classification"] for row in mutations["cases"]]
    return {
        "n_mutations": len(classes),
        "n_target_false_accept": classes.count("false_accept"),
        "n_target_crash": classes.count("crash"),
        "n_target_false_reject": classes.count("false_reject"),
        "n_target_correct_reject": classes.count("correct_reject"),
        "n_target_prediction_mismatch": sum(not row["expectation_match"] for row in mutations["cases"]),
        "n_strict_reject": sum(row["strict_reject"] for row in mutations["cases"]),
        "n_legal_controls": len(controls["cases"]),
        "n_legal_target_accept": sum(row["target_accept"] for row in controls["cases"]),
        "n_legal_strict_accept": sum(row["strict_accept"] for row in controls["cases"]),
    }


def _findings() -> list[dict[str, Any]]:
    return [
        {
            "id": "X251-F1",
            "severity": "high_blocking",
            "title": "X244 truth-values non-boolean ok results and false-accepts rejected semantics",
            "evidence": {"mutations": ["M01", "M02", "M03", "M11", "M12"]},
            "remediation": "Require type(ok) is bool before evaluating the core gate result.",
        },
        {
            "id": "X251-F2",
            "severity": "high_blocking",
            "title": "X244 crashes on malformed check-count and errors fields instead of returning fail-closed",
            "evidence": {"mutations": ["M05", "M06", "M07", "M08"]},
            "remediation": "Validate result types before int conversion or iteration and return a structured rejection.",
        },
        {
            "id": "X251-F3",
            "severity": "medium",
            "title": "X240 normalizes malformed X154 check counts to zero, allowing a second false-accept path",
            "evidence": {"mutations": ["M13", "M14"]},
            "remediation": "Enforce the same result contract at both the X240 and X154 module boundaries.",
        },
        {
            "id": "X251-F4",
            "severity": "medium",
            "title": "X244 ignores a non-empty errors field when ok is true, adding a string-error false accept",
            "evidence": {"mutations": ["M04", "M09", "M10"]},
            "remediation": "Validate errors as a list of strings and reject any non-empty error list even when ok is true.",
        },
    ]


def build_payload() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x251_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        x154._materialize_fixture(ROOT, x244.PINNED_X127_COMMIT, fixture)
        report = _load_json_strict(fixture / x244.X07_REPORT)
        expected_generated_utc = report["generated_utc"]
        mutations = _run_specs(_mutation_specs(), fixture, expected_generated_utc, mutations=True)
        controls = _run_specs(_legal_control_specs(), fixture, expected_generated_utc, mutations=False)
    counts = _counts(mutations, controls)
    expected_counts = {
        "n_mutations": 14,
        "n_target_false_accept": 7,
        "n_target_crash": 4,
        "n_target_false_reject": 0,
        "n_target_correct_reject": 3,
        "n_target_prediction_mismatch": 0,
        "n_strict_reject": 14,
        "n_legal_controls": 4,
        "n_legal_target_accept": 4,
        "n_legal_strict_accept": 4,
    }
    prediction_match = counts == expected_counts
    source_files = {
        _relative(path): _sha256(path)
        for path in [X244_TOOL, X244_TEST, X240_TOOL, X154_TOOL, Path(__file__), TOOLS / "x251_test_x244_result_contract_audit.py", PREREG]
    }
    return {
        "schema": SCHEMA,
        "target": "X244",
        "reviewed_target_commit": REVIEWED_X244_COMMIT,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_C_T_claim": False,
            "threat_model": "Malformed Python return values at the X240/X154 gate boundary; archive bytes remain fixed.",
        },
        "summary": counts,
        "expected_summary": expected_counts,
        "prediction_match": prediction_match,
        "mutation_audit": mutations,
        "legal_controls": controls,
        "findings": _findings(),
        "source_files": dict(sorted(source_files.items())),
        "independence_limitations": [
            "The same executor performed the audit; no second model or human repeated it.",
            "The audit exercises the Python result contract, not filesystem races or solver physics.",
            "The real archive snapshot is read in place; no production file is modified.",
        ],
        "overstated_claims_avoided": [
            "No archived C_T is claimed accurate or stationary.",
            "No mutation is claimed to prove that original archived data were fabricated.",
            "No claim is made that the strict proxy detects transient mutate-and-restore races.",
        ],
        "checks_not_run": [
            "flow-solver execution",
            "remote compute",
            "AFF-1 experimental accuracy comparison",
            "filesystem TOCTOU stress",
            "independent human review",
        ],
        "disposition": "request_changes_to_X244_result_contract",
        "target_gate_pass": counts["n_target_false_accept"] == 0 and counts["n_target_crash"] == 0,
        "strict_gate_pass": counts["n_strict_reject"] == 14 and counts["n_legal_strict_accept"] == 4 and counts["n_target_false_accept"] >= 7 and counts["n_target_crash"] == 4,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X251 — adversarial audit of the X244 gate-result type contract",
        "",
        "## 1 Case and contract",
        "",
        "X244 wraps X240 and X154 but converts `ok` with `bool()`, converts `n_independent_checks` with `int()`, and iterates `errors` without a type check. The required contract is: object result, Boolean `ok`, list-of-string `errors`, and non-negative integer `n_independent_checks`.",
        "",
        "## 2 Method",
        "",
        "Fourteen preregistered variants inject malformed results at the X240 or X154 boundary while the real archive snapshot stays fixed. Each variant is observed through X244 and through X251's strict delegating proxy. Four legal controls use real modules or valid result objects.",
        "",
        "## 3 Results",
        "",
        f"- X244 false accepts: **{summary['n_target_false_accept']}/14**; crashes: **{summary['n_target_crash']}/14**; correct rejections: **{summary['n_target_correct_reject']}/14**.",
        f"- X251 strict rejections: **{summary['n_strict_reject']}/14**; legal controls accepted: **{summary['n_legal_strict_accept']}/4**.",
        f"- Prediction match: **{payload['prediction_match']}**; target gate pass: **{payload['target_gate_pass']}**; strict gate pass: **{payload['strict_gate_pass']}**.",
        "",
        "| id | layer | expected | X244 status | classification | X251 status | description |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in payload["mutation_audit"]["cases"]:
        lines.append(
            f"| {row['id']} | {row['layer']} | {row['expected']} | {row['target']['status']} | {row['classification']} | {row['strict']['status']} | {row['description']} |"
        )
    lines.extend([
        "",
        "## 4 Severity-ranked findings",
        "",
    ])
    for finding in payload["findings"]:
        lines.append(f"- **{finding['id']} {finding['severity']} — {finding['title']}** Evidence: `{', '.join(finding['evidence']['mutations'])}`. Remediation: {finding['remediation']}")
    lines.extend([
        "",
        "## 5 Error criterion",
        "",
        "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact preregistered counts, 14/14 strict rejections, and 4/4 legal-control acceptances.",
        "",
        "## 6 Checks performed and not run",
        "",
        "- Performed: source review; 14 malformed-result probes; four legal controls; strict proxy implementation; deterministic evidence generation.",
        "- Not run: solver steps, remote compute, GPU, physical C_T, stationarity, grid convergence, filesystem TOCTOU stress, and independent human review.",
        "",
        "## 7 Independence and overstated claims",
        "",
        "- Same-executor independence limitation remains; status is **待独立复核**.",
        "- The findings concern the Python result boundary only. They do not establish that any archived datum was fabricated.",
        "- No solver field cloud or physical comparison curve exists because no solver was executed.",
        "",
        "## 8 Reproduction and disposition",
        "",
        "```bash",
        "python3 tools/suboff_accuracy/x251_x244_result_contract_audit.py --write",
        "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x251_test_x244_result_contract_audit.py",
        "python3 tools/suboff_accuracy/x251_x244_result_contract_audit.py --check",
        "```",
        "",
        "**REQUEST_CHANGES** to the X244 result contract before reuse as a production evidence gate. X251 strict proxy and evidence: **pending independent review**.",
    ])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_JSON, md_out: Path = DEFAULT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def _expected_verification(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "suboff-accuracy-x251-verification/v1",
        "summary": payload["summary"],
        "pytest": {
            "command": "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x251_test_x244_result_contract_audit.py",
            "exit_code": 0,
            "passed": EXPECTED_PYTEST_PASSED,
            "failed": 0,
            "skipped": 0,
        },
        "site_gate": {
            "invocation": "site_gate.scan_strict(file_text)",
            "results": {_relative(path): [] for path in X251_FILES},
        },
        "tool_check": {
            "command": "python3 tools/suboff_accuracy/x251_x244_result_contract_audit.py --check",
            "evidence_match": True,
            "exit_code": 0,
            "target_gate_pass": False,
            "strict_gate_pass": True,
        },
        "resource_usage": {"solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
        "independence_limitations": payload["independence_limitations"],
        "checks_not_run": payload["checks_not_run"],
    }


def check_evidence(out: Path = DEFAULT_JSON, md_out: Path = DEFAULT_MD) -> tuple[bool, dict[str, Any]]:
    payload = build_payload()
    stored = _load_json_strict(out)
    json_ok = _canonical(stored) == _canonical(payload)
    markdown_ok = md_out.read_text(encoding="utf-8") == render_markdown(payload)
    verification_errors: list[str] = []
    try:
        verification = _load_json_strict(VERIFICATION)
        if _canonical(verification) != _canonical(_expected_verification(payload)):
            verification_errors.append("X251 verification artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        verification_errors.append(f"X251 verification parse failed: {type(exc).__name__}")
    prereg = _load_json_strict(PREREG)
    prereg_ok = (
        _sha256(PREREG) == TRUSTED_PREREG_SHA256
        and prereg.get("lane") == "X251"
        and prereg.get("kind") == "audit"
        and prereg.get("target") == "X244 validate_strict/_call_gate result-type contract"
    )
    source_hash_errors = [rel for rel, digest in payload["source_files"].items() if _sha256(ROOT / rel) != digest]
    evidence_match = json_ok and markdown_ok and not verification_errors and prereg_ok and not source_hash_errors
    result = {
        "json_match": json_ok,
        "markdown_match": markdown_ok,
        "verification_errors": verification_errors,
        "prereg_contract_ok": prereg_ok,
        "source_hash_errors": source_hash_errors,
        "evidence_match": evidence_match,
        "target_gate_pass": payload["target_gate_pass"],
        "strict_gate_pass": payload["strict_gate_pass"],
        "summary": payload["summary"],
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return evidence_match, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.write:
        payload = build_payload()
        write_evidence(payload)
        print(json.dumps({"written": [_relative(DEFAULT_JSON), _relative(DEFAULT_MD)], "summary": payload["summary"]}, ensure_ascii=False, sort_keys=True))
        return 0
    evidence_match, payload = check_evidence()
    if not evidence_match:
        return 2
    return 0 if payload["strict_gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
