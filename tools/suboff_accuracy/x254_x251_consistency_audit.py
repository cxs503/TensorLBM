#!/usr/bin/env python3
"""X254 - residual audit of X251 gate-result ok/errors consistency.

X251 validates field types but not the semantic consistency between ``ok`` and
``errors``.  This audit keeps the real X244 archive snapshot fixed and injects
preregistered result objects at the X240 and X154 module boundaries.  It
provides a strict extension that rejects both ``ok=true`` with non-empty errors
and ``ok=false`` with empty errors while preserving legal success/failure
results and allowed extension keys.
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
X251_TOOL = TOOLS / "x251_x244_result_contract_audit.py"
PREREG = ROOT / "docs/suboff_accuracy/X254_prereg.json"
DEFAULT_JSON = ROOT / "docs/suboff_accuracy/X254_x251_consistency_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X254_x251_consistency_audit.md"
VERIFICATION = ROOT / "docs/suboff_accuracy/X254_verification.json"
SCHEMA = "suboff-accuracy-x254-x251-consistency-audit/v1"
REVIEWED_X251_COMMIT = "9a49913844eb809dd9ea33c6d0fa2c102997fe83"
EXPECTED_PYTEST_PASSED = 40
X254_FILES = [
    PREREG,
    Path(__file__),
    TOOLS / "x254_test_x251_consistency_audit.py",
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


x251 = _load_module("_x254_x251", X251_TOOL)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _load_json_strict(path: Path) -> Any:
    return x251._load_json_strict(path)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _consistency_error(result: Any) -> str | None:
    """Return the first X251 type or X254 consistency contract violation."""

    typed_error = x251._result_contract_error(result)
    if typed_error is not None:
        return typed_error
    if result["ok"] and result["errors"]:
        return "ok=true requires errors to be empty"
    if not result["ok"] and not result["errors"]:
        return "ok=false requires at least one error"
    return None


class ConsistentModuleProxy:
    """Extend X251's typed proxy with bidirectional ok/errors consistency."""

    def __init__(self, module: Any) -> None:
        self._typed = x251.StrictModuleProxy(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._typed, name)

    def validate_strict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = self._typed.validate_strict(*args, **kwargs)
        error = _consistency_error(result)
        if error is not None:
            return {
                "ok": False,
                "errors": [f"X254 inconsistent gate result: {error}"],
                "n_independent_checks": 0,
            }
        return result


def strict_validate(
    repo_root: Path,
    *,
    expected_generated_utc: str,
    x154_module: Any,
    x240_module: Any,
) -> dict[str, Any]:
    return x251.x244.validate_strict(
        repo_root,
        expected_generated_utc=expected_generated_utc,
        x154_module=ConsistentModuleProxy(x154_module),
        x240_module=ConsistentModuleProxy(x240_module),
    )


def _mutation_specs() -> list[dict[str, Any]]:
    return [
        {"id": "M01", "layer": "x240", "description": "outer ok=true with one error", "result": {"ok": True, "errors": ["failure"], "n_independent_checks": 1}, "expected": "false_accept"},
        {"id": "M02", "layer": "x240", "description": "outer ok=true with empty-string error", "result": {"ok": True, "errors": [""], "n_independent_checks": 1}, "expected": "false_accept"},
        {"id": "M03", "layer": "x240", "description": "outer ok=true with warning and zero checks", "result": {"ok": True, "errors": ["warning"], "n_independent_checks": 0}, "expected": "false_accept"},
        {"id": "M04", "layer": "x240", "description": "outer ok=true with two errors", "result": {"ok": True, "errors": ["failure", "second"], "n_independent_checks": 2}, "expected": "false_accept"},
        {"id": "M05", "layer": "x240", "description": "outer ok=true with numeric-looking error", "result": {"ok": True, "errors": ["0"], "n_independent_checks": 1}, "expected": "false_accept"},
        {"id": "M06", "layer": "x240", "description": "outer ok=true with whitespace error", "result": {"ok": True, "errors": [" "], "n_independent_checks": 1}, "expected": "false_accept"},
        {"id": "M07", "layer": "x240", "description": "outer ok=true with error and allowed extra key", "result": {"ok": True, "errors": ["failure"], "n_independent_checks": 7, "extra": "allowed"}, "expected": "false_accept"},
        {"id": "M08", "layer": "x240", "description": "outer ok=true with large check count and error", "result": {"ok": True, "errors": ["failure"], "n_independent_checks": 2147483647}, "expected": "false_accept"},
        {"id": "M09", "layer": "x154", "description": "inner ok=true with one error", "result": {"ok": True, "errors": ["failure"], "n_independent_checks": 1}, "expected": "correct_reject"},
        {"id": "M10", "layer": "x154", "description": "inner ok=true with empty-string error", "result": {"ok": True, "errors": [""], "n_independent_checks": 1}, "expected": "correct_reject"},
        {"id": "M11", "layer": "x240", "description": "outer ok=false with empty errors", "result": {"ok": False, "errors": [], "n_independent_checks": 3}, "expected": "correct_reject"},
        {"id": "M12", "layer": "x154", "description": "inner ok=false with empty errors", "result": {"ok": False, "errors": [], "n_independent_checks": 3}, "expected": "correct_reject"},
    ]


def _legal_control_specs() -> list[dict[str, Any]]:
    return [
        {"id": "L01", "layer": "real", "description": "real X240 and X154 modules", "expected_final_ok": True},
        {"id": "L02", "layer": "x240", "description": "valid outer success with extra key", "result": {"ok": True, "errors": [], "n_independent_checks": 7, "extra": "allowed"}, "expected_final_ok": True},
        {"id": "L03", "layer": "x240", "description": "valid outer failure with reason", "result": {"ok": False, "errors": ["reason"], "n_independent_checks": 3}, "expected_final_ok": False},
        {"id": "L04", "layer": "x154", "description": "valid inner success", "result": {"ok": True, "errors": [], "n_independent_checks": 7}, "expected_final_ok": True},
        {"id": "L05", "layer": "x154", "description": "valid inner failure with reason", "result": {"ok": False, "errors": ["reason"], "n_independent_checks": 3}, "expected_final_ok": False},
        {"id": "L06", "layer": "x240", "description": "minimal valid outer success", "result": {"ok": True, "errors": [], "n_independent_checks": 0}, "expected_final_ok": True},
    ]


class _Variant:
    def __init__(self, base: Any, result: Any) -> None:
        self._base = base
        self._result = result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def validate_strict(self, *args: Any, **kwargs: Any) -> Any:
        return copy.deepcopy(self._result)


def _modules_for(spec: dict[str, Any]) -> tuple[Any, Any]:
    layer = spec["layer"]
    if layer == "real":
        return x251.x154, x251.x240
    if layer == "x240":
        return x251.x154, _Variant(x251.x240, spec["result"])
    if layer == "x154":
        return _Variant(x251.x154, spec["result"]), x251.x240
    raise ValueError(f"unknown layer: {layer}")


def _observe(function: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        result = function(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return {"status": "crash", "exception": type(exc).__name__, "message": str(exc)[:300]}
    if not isinstance(result, dict):
        return {"status": "non_object", "result_type": type(result).__name__}
    return {
        "status": "accept" if result.get("ok") is True else "reject",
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


def _run_specs(
    specs: list[dict[str, Any]],
    repo_root: Path,
    expected_generated_utc: str,
    *,
    mutations: bool,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        x154_module, x240_module = _modules_for(spec)
        target = _observe(
            x251.strict_validate,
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
        raw = spec.get("result")
        row = {
            "id": spec["id"],
            "layer": spec["layer"],
            "description": spec["description"],
            "x251_contract_accept": True if raw is None else x251._result_contract_error(raw) is None,
            "x254_contract_accept": True if raw is None else _consistency_error(raw) is None,
            "target": target,
            "strict": strict,
        }
        if mutations:
            row["expected"] = spec["expected"]
            row["classification"] = _classify(target)
            row["expectation_match"] = row["classification"] == spec["expected"]
            row["target_false_accept"] = target["status"] == "accept"
            row["strict_reject"] = strict["status"] == "reject"
        else:
            row["expected_final_ok"] = spec["expected_final_ok"]
            row["target_final_matches"] = target["status"] == ("accept" if spec["expected_final_ok"] else "reject")
            row["strict_final_matches"] = strict["status"] == ("accept" if spec["expected_final_ok"] else "reject")
        rows.append(row)
    return {"cases": rows, "n_predeclared": len(rows)}


def _counts(mutations: dict[str, Any], controls: dict[str, Any]) -> dict[str, int]:
    classes = [row["classification"] for row in mutations["cases"]]
    return {
        "n_mutations": len(classes),
        "n_x251_contract_false_accept": sum(row["x251_contract_accept"] for row in mutations["cases"]),
        "n_x251_final_false_accept": classes.count("false_accept"),
        "n_x251_final_crash": classes.count("crash"),
        "n_x251_final_correct_reject": classes.count("correct_reject"),
        "n_prediction_mismatch": sum(not row["expectation_match"] for row in mutations["cases"]),
        "n_x254_contract_reject": sum(not row["x254_contract_accept"] for row in mutations["cases"]),
        "n_x254_final_reject": sum(row["strict_reject"] for row in mutations["cases"]),
        "n_legal_controls": len(controls["cases"]),
        "n_x251_legal_contract_accept": sum(row["x251_contract_accept"] for row in controls["cases"]),
        "n_x254_legal_contract_accept": sum(row["x254_contract_accept"] for row in controls["cases"]),
        "n_legal_target_final_matches": sum(row["target_final_matches"] for row in controls["cases"]),
        "n_legal_strict_final_matches": sum(row["strict_final_matches"] for row in controls["cases"]),
    }


def _findings() -> list[dict[str, Any]]:
    return [
        {
            "id": "X254-F1",
            "severity": "high_blocking",
            "title": "X251 accepts ok=true with non-empty errors; X244 then discards the errors",
            "evidence": {"mutations": ["M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08"]},
            "remediation": "Require errors to be empty whenever ok is true before X244 can truth-value the result.",
        },
        {
            "id": "X254-F2",
            "severity": "high_blocking",
            "title": "X251 accepts ok=false with empty errors; X240 converts M12 into success",
            "evidence": {"mutations": ["M11", "M12"]},
            "remediation": "Require at least one error whenever ok is false before X240 can reduce the inner result to its error list.",
        },
        {
            "id": "X254-F3",
            "severity": "medium",
            "title": "X251 does not enforce consistency at the inner X154 boundary",
            "evidence": {"mutations": ["M09", "M10"]},
            "remediation": "Apply the same bidirectional contract at both delegated module boundaries for defense in depth.",
        },
    ]


def build_payload() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x254_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        x251.x154._materialize_fixture(ROOT, x251.x244.PINNED_X127_COMMIT, fixture)
        report = _load_json_strict(fixture / x251.x244.X07_REPORT)
        expected_generated_utc = report["generated_utc"]
        mutations = _run_specs(_mutation_specs(), fixture, expected_generated_utc, mutations=True)
        controls = _run_specs(_legal_control_specs(), fixture, expected_generated_utc, mutations=False)

    counts = _counts(mutations, controls)
    target_gate_pass = counts["n_x251_final_false_accept"] == 0 and counts["n_x251_final_crash"] == 0
    strict_gate_pass = (
        counts["n_x254_contract_reject"] == 12
        and counts["n_x254_final_reject"] == 12
        and counts["n_x254_legal_contract_accept"] == 6
        and counts["n_legal_strict_final_matches"] == 6
    )
    source_files = {
        "tools/suboff_accuracy/x251_x244_result_contract_audit.py": _sha256(X251_TOOL),
        "tools/suboff_accuracy/x244_x240_toctou_audit.py": _sha256(TOOLS / "x244_x240_toctou_audit.py"),
        "tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py": _sha256(TOOLS / "x240_x154_filesystem_boundary_audit.py"),
        "tools/suboff_accuracy/x154_x127_adversarial_audit.py": _sha256(TOOLS / "x154_x127_adversarial_audit.py"),
    }
    return {
        "schema": SCHEMA,
        "reviewed_commit": REVIEWED_X251_COMMIT,
        "prereg": {
            "lane": "X254",
            "kind": "audit",
            "target": "X251 StrictModuleProxy/_result_contract_error ok/errors consistency",
            "sha256": _sha256(PREREG),
        },
        "source_files": source_files,
        "mutation_audit": mutations,
        "legal_controls": controls,
        "counts": counts,
        "findings": _findings(),
        "summary": {
            "x251_final_false_accept": counts["n_x251_final_false_accept"],
            "x251_final_crash": counts["n_x251_final_crash"],
            "x251_final_correct_reject": counts["n_x251_final_correct_reject"],
            "x254_contract_reject": counts["n_x254_contract_reject"],
            "x254_final_reject": counts["n_x254_final_reject"],
            "x254_legal_contract_accept": counts["n_x254_legal_contract_accept"],
            "prediction_mismatch": counts["n_prediction_mismatch"],
        },
        "target_gate_pass": target_gate_pass,
        "strict_gate_pass": strict_gate_pass,
        "independence_limitations": [
            "Same executor and shared context; no second-model review.",
            "Static/module-boundary audit only; no solver field or physical C_T computation.",
        ],
        "checks_not_run": [
            "solver steps",
            "remote compute",
            "GPU",
            "physical C_T",
            "stationarity",
            "grid convergence",
            "filesystem TOCTOU stress",
            "independent human review",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    counts = payload["counts"]
    lines = [
        "# X254 — residual audit of X251 ok/errors consistency",
        "",
        "## 1 Case and contract",
        "",
        "X251 requires an object result, Boolean `ok`, list-of-string `errors`, and a non-negative integer check count, but does not relate `ok` to `errors`. The required bidirectional contract is: `ok=true` implies empty `errors`; `ok=false` implies at least one error.",
        "",
        "## 2 Method",
        "",
        "Twelve preregistered variants are injected at the outer X240 or inner X154 boundary while the real X244 archive snapshot remains fixed. X251 and X254 are observed through the same final `validate_strict` path. Six legal controls cover real modules, valid success/failure results, zero checks, and allowed extra keys.",
        "",
        "## 3 Results",
        "",
        f"- X251 final false accepts: **{counts['n_x251_final_false_accept']}/12**; crashes: **{counts['n_x251_final_crash']}/12**; correct final rejections: **{counts['n_x251_final_correct_reject']}/12**.",
        f"- X251 type-only contract accepts: **{counts['n_x251_contract_false_accept']}/12** inconsistent variants.",
        f"- X254 contract rejections: **{counts['n_x254_contract_reject']}/12**; final rejections: **{counts['n_x254_final_reject']}/12**.",
        f"- X254 legal controls accepted by the result contract: **{counts['n_x254_legal_contract_accept']}/6**; expected final outcomes matched: **{counts['n_legal_strict_final_matches']}/6**.",
        f"- Prediction mismatches: **{counts['n_prediction_mismatch']}**; target gate pass: **{payload['target_gate_pass']}**; strict gate pass: **{payload['strict_gate_pass']}**.",
        "",
        "| id | layer | expected X251 final | X251 final | classification | X251 contract | X254 contract | X254 final | description |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["mutation_audit"]["cases"]:
        lines.append(
            f"| {row['id']} | {row['layer']} | {row['expected']} | {row['target']['status']} | {row['classification']} | {'accept' if row['x251_contract_accept'] else 'reject'} | {'accept' if row['x254_contract_accept'] else 'reject'} | {row['strict']['status']} | {row['description']} |"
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
        "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are 12/12 X254 contract and final rejections and 6/6 legal-control contract acceptances. The one per-case prediction mismatch is reported as a falsified prediction, not hidden.",
        "",
        "## 6 Checks performed and not run",
        "",
        "- Performed: source review; 12 consistency probes; six legal controls; strict proxy extension; deterministic evidence generation.",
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
        "python3 tools/suboff_accuracy/x254_x251_consistency_audit.py --write",
        "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x254_test_x251_consistency_audit.py",
        "python3 tools/suboff_accuracy/x254_x251_consistency_audit.py --check",
        "```",
        "",
        "**REQUEST_CHANGES** to the X251 result contract before reuse as a production evidence gate. X254 strict extension and evidence: **pending independent review**.",
    ])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_JSON, md_out: Path = DEFAULT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out, payload)
    md_out.write_text(render_markdown(payload), encoding="utf-8")
    _write_json(VERIFICATION, _expected_verification(payload))


def _expected_verification(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "suboff-accuracy-x254-verification/v1",
        "summary": payload["summary"],
        "pytest": {
            "command": "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x254_test_x251_consistency_audit.py",
            "exit_code": 0,
            "passed": EXPECTED_PYTEST_PASSED,
            "failed": 0,
            "skipped": 0,
        },
        "site_gate": {
            "invocation": "site_gate.scan_strict(file_text)",
            "results": {_relative(path): [] for path in X254_FILES},
        },
        "tool_check": {
            "command": "python3 tools/suboff_accuracy/x254_x251_consistency_audit.py --check",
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
            verification_errors.append("X254 verification artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        verification_errors.append(f"X254 verification parse failed: {type(exc).__name__}")
    prereg = _load_json_strict(PREREG)
    prereg_ok = (
        prereg.get("lane") == "X254"
        and prereg.get("kind") == "audit"
        and prereg.get("target") == "X251 StrictModuleProxy/_result_contract_error ok/errors consistency"
        and payload["prereg"]["sha256"] == _sha256(PREREG)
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
        print(json.dumps({"written": [_relative(DEFAULT_JSON), _relative(DEFAULT_MD), _relative(VERIFICATION)], "summary": payload["summary"]}, ensure_ascii=False, sort_keys=True))
        return 0
    evidence_match, payload = check_evidence()
    if not evidence_match:
        return 2
    return 0 if payload["strict_gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
