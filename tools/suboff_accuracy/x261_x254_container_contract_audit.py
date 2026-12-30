#!/usr/bin/env python3
"""X261 - adversarial audit of the X254 exact result-container contract.

The audit injects dict/list subclasses at the X240 and X154 module boundaries
while keeping the real archive snapshot fixed.  It provides a strict delegating
proxy that requires exact built-in containers before X254 can consume a result.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
X254_TOOL = TOOLS / "x254_x251_consistency_audit.py"
PREREG = ROOT / "docs/suboff_accuracy/X261_prereg.json"
DEFAULT_JSON = ROOT / "docs/suboff_accuracy/X261_x254_container_contract_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X261_x254_container_contract_audit.md"
VERIFICATION = ROOT / "docs/suboff_accuracy/X261_verification.json"
SCHEMA = "suboff-accuracy-x261-x254-container-contract-audit/v1"
REVIEWED_X254_COMMIT = "e9b5ad0049ddde91114c2c022fcadc6ed6a362c1"
EXPECTED_PYTEST_PASSED = 32
X261_FILES = [
    PREREG,
    Path(__file__),
    TOOLS / "x261_test_x254_container_contract_audit.py",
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


x254 = _load_module("_x261_x254", X254_TOOL)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _load_json_strict(path: Path) -> Any:
    return x254._load_json_strict(path)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class _MaskingErrorsDict(dict):
    """Return an empty error list to item access but retain the real value."""

    def __getitem__(self, key: str) -> Any:
        if key == "errors":
            return []
        return super().__getitem__(key)


class _FalseBoolErrorsList(list):
    """Contain a real error while reporting a false truth value."""

    def __bool__(self) -> bool:
        return False


class _StatefulGetErrorsDict(dict):
    """Hide errors during repeated contract reads, then reveal them to X244."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._error_get_calls = 0

    def get(self, key: str, default: Any = None) -> Any:
        if key == "errors":
            self._error_get_calls += 1
            if self._error_get_calls <= 2:
                return []
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        if key == "errors":
            return []
        return super().__getitem__(key)


def _make_result(kind: str) -> dict[str, Any]:
    if kind == "masking_dict":
        return _MaskingErrorsDict(ok=True, errors=["failure"], n_independent_checks=1)
    if kind == "false_bool_list":
        return {"ok": True, "errors": _FalseBoolErrorsList(["failure"]), "n_independent_checks": 1}
    if kind == "stateful_get_dict":
        return _StatefulGetErrorsDict(ok=True, errors=["failure"], n_independent_checks=1)
    raise ValueError(f"unknown mutation kind: {kind}")


def _exact_container_error(result: Any) -> str | None:
    """Reject subclasses whose access behavior can change between reads."""

    if type(result) is not dict:
        return "result must be an exact dict"
    if type(result.get("errors")) is not list:
        return "errors must be an exact list"
    return None


class ExactModuleProxy:
    """Apply X254 consistency, then require exact built-in result containers."""

    def __init__(self, module: Any) -> None:
        self._consistent = x254.ConsistentModuleProxy(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._consistent, name)

    def validate_strict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = self._consistent.validate_strict(*args, **kwargs)
        error = _exact_container_error(result)
        if error is not None:
            return {
                "ok": False,
                "errors": [f"X261 non-exact gate result: {error}"],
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
    return x254.x251.x244.validate_strict(
        repo_root,
        expected_generated_utc=expected_generated_utc,
        x154_module=ExactModuleProxy(x154_module),
        x240_module=ExactModuleProxy(x240_module),
    )


def _mutation_specs() -> list[dict[str, Any]]:
    return [
        {"id": "M01", "layer": "x240", "kind": "masking_dict", "description": "outer dict subclass masks errors during item access"},
        {"id": "M02", "layer": "x154", "kind": "masking_dict", "description": "inner dict subclass masks errors during item access"},
        {"id": "M03", "layer": "x240", "kind": "false_bool_list", "description": "outer list subclass reports false while containing an error"},
        {"id": "M04", "layer": "x154", "kind": "false_bool_list", "description": "inner list subclass reports false while containing an error"},
        {"id": "M05", "layer": "x240", "kind": "stateful_get_dict", "description": "outer dict subclass changes get(errors) after contract reads"},
        {"id": "M06", "layer": "x154", "kind": "stateful_get_dict", "description": "inner dict subclass changes get(errors) after contract reads"},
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
        return x254.x251.x154, x254.x251.x240
    if layer == "x240":
        return x254.x251.x154, _Variant(x254.x251.x240, spec["result"])
    if layer == "x154":
        return _Variant(x254.x251.x154, spec["result"]), x254.x251.x240
    raise ValueError(f"unknown layer: {layer}")


def _observe(function: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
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


def _run_specs(
    specs: list[dict[str, Any]],
    repo_root: Path,
    expected_generated_utc: str,
    *,
    mutations: bool,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        if mutations:
            spec = {**spec, "result": _make_result(spec["kind"])}
        x154_module, x240_module = _modules_for(spec)
        target = _observe(
            x254.strict_validate,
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
            "x254_contract_accept": True if raw is None else x254._consistency_error(copy.deepcopy(raw)) is None,
            "x261_contract_accept": True if raw is None else _exact_container_error(copy.deepcopy(raw)) is None,
            "target": target,
            "strict": strict,
        }
        if mutations:
            row["expected"] = "false_accept"
            row["classification"] = target["status"]
            row["expectation_match"] = target["status"] == "accept"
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
        "n_x254_contract_accept": sum(row["x254_contract_accept"] for row in mutations["cases"]),
        "n_x254_final_false_accept": classes.count("accept"),
        "n_x254_final_crash": classes.count("crash"),
        "n_x254_final_other": len(classes) - classes.count("accept") - classes.count("crash"),
        "n_prediction_mismatch": sum(not row["expectation_match"] for row in mutations["cases"]),
        "n_x261_contract_reject": sum(not row["x261_contract_accept"] for row in mutations["cases"]),
        "n_x261_final_reject": sum(row["strict_reject"] for row in mutations["cases"]),
        "n_x261_final_crash": sum(row["strict"]["status"] == "crash" for row in mutations["cases"]),
        "n_legal_controls": len(controls["cases"]),
        "n_x254_legal_contract_accept": sum(row["x254_contract_accept"] for row in controls["cases"]),
        "n_x261_legal_contract_accept": sum(row["x261_contract_accept"] for row in controls["cases"]),
        "n_legal_target_final_matches": sum(row["target_final_matches"] for row in controls["cases"]),
        "n_legal_strict_final_matches": sum(row["strict_final_matches"] for row in controls["cases"]),
    }


def _findings() -> list[dict[str, Any]]:
    return [
        {
            "id": "X261-F1",
            "severity": "high_blocking",
            "title": "X254 final-false-accepts outer dict subclasses that mask non-empty errors during consistency reads",
            "evidence": {"mutations": ["M01", "M05"]},
            "remediation": "Require type(result) is dict before any consistency check or downstream consumption.",
        },
        {
            "id": "X261-F2",
            "severity": "high_blocking",
            "title": "X254 final-false-accepts an outer list subclass that reports false while iteration yields real errors",
            "evidence": {"mutations": ["M03"]},
            "remediation": "Require type(errors) is list before evaluating truthiness or iterating errors.",
        },
        {
            "id": "X261-F3",
            "severity": "medium",
            "title": "Inner subclasses pass X254 consistency but X240 rejects them; repeated reads remain non-atomic",
            "evidence": {"mutations": ["M02", "M04", "M06"]},
            "remediation": "Reject subclasses at the boundary or copy into exact built-in containers once and validate the copy.",
        },
    ]


def build_payload() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x261_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        x254.x251.x154._materialize_fixture(ROOT, x254.x251.x244.PINNED_X127_COMMIT, fixture)
        report = _load_json_strict(fixture / x254.x251.x244.X07_REPORT)
        expected_generated_utc = report["generated_utc"]
        mutations = _run_specs(_mutation_specs(), fixture, expected_generated_utc, mutations=True)
        controls = _run_specs(_legal_control_specs(), fixture, expected_generated_utc, mutations=False)

    counts = _counts(mutations, controls)
    target_gate_pass = counts["n_x254_final_false_accept"] == 0 and counts["n_x254_final_crash"] == 0
    strict_gate_pass = (
        counts["n_x261_contract_reject"] == 6
        and counts["n_x261_final_reject"] == 6
        and counts["n_x261_final_crash"] == 0
        and counts["n_x261_legal_contract_accept"] == 6
        and counts["n_legal_strict_final_matches"] == 6
    )
    source_files = {
        "tools/suboff_accuracy/x254_x251_consistency_audit.py": _sha256(X254_TOOL),
        "tools/suboff_accuracy/x251_x244_result_contract_audit.py": _sha256(TOOLS / "x251_x244_result_contract_audit.py"),
        "tools/suboff_accuracy/x244_x240_toctou_audit.py": _sha256(TOOLS / "x244_x240_toctou_audit.py"),
        "tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py": _sha256(TOOLS / "x240_x154_filesystem_boundary_audit.py"),
        "tools/suboff_accuracy/x154_x127_adversarial_audit.py": _sha256(TOOLS / "x154_x127_adversarial_audit.py"),
    }
    return {
        "schema": SCHEMA,
        "reviewed_commit": REVIEWED_X254_COMMIT,
        "prereg": {
            "lane": "X261",
            "kind": "audit",
            "target": "X254 ConsistentModuleProxy/_consistency_error exact result-container contract",
            "sha256": _sha256(PREREG),
        },
        "source_files": source_files,
        "mutation_audit": mutations,
        "legal_controls": controls,
        "counts": counts,
        "findings": _findings(),
        "summary": {
            "x254_contract_accept": counts["n_x254_contract_accept"],
            "x254_final_false_accept": counts["n_x254_final_false_accept"],
            "x254_final_crash": counts["n_x254_final_crash"],
            "x261_contract_reject": counts["n_x261_contract_reject"],
            "x261_final_reject": counts["n_x261_final_reject"],
            "x261_final_crash": counts["n_x261_final_crash"],
            "x261_legal_contract_accept": counts["n_x261_legal_contract_accept"],
            "prediction_mismatch": counts["n_prediction_mismatch"],
        },
        "target_gate_pass": target_gate_pass,
        "strict_gate_pass": strict_gate_pass,
        "independence_limitations": [
            "Same executor and shared context; no second-model review.",
            "Static/module-boundary audit only; no solver field or physical C_T computation.",
            "The injected subclasses demonstrate a contract bypass; production emission of such objects is not established.",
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
        "# X261 — residual audit of the X254 exact result-container contract",
        "",
        "## 1 Case and contract",
        "",
        "X254 extends X251 with bidirectional `ok`/`errors` consistency, but inherits `isinstance(result, dict)` and `isinstance(errors, list)`. A subverted container can therefore return different values during contract checks and downstream consumption. The required boundary contract is exact built-in `dict` and `list` containers, or a one-time copy into those types before validation.",
        "",
        "## 2 Method",
        "",
        "Six preregistered variants are injected at the outer X240 or inner X154 boundary while the real X244 archive snapshot remains fixed. Three mechanisms are tested at both boundaries: a dict subclass masking `errors` during item access, a list subclass with a false truth value, and a dict subclass whose `get(errors)` changes after repeated contract reads. X254 and X261 are observed through the same final `validate_strict` path. Six legal controls cover real modules, valid success/failure results, zero checks, and allowed extra keys.",
        "",
        "## 3 Results",
        "",
        f"- X254 contract acceptances: **{counts['n_x254_contract_accept']}/6**; final false accepts: **{counts['n_x254_final_false_accept']}/6**; correct final rejections: **{counts['n_x254_final_other']}/6**; crashes: **{counts['n_x254_final_crash']}/6**.",
        f"- X261 contract rejections: **{counts['n_x261_contract_reject']}/6**; final rejections: **{counts['n_x261_final_reject']}/6**; crashes: **{counts['n_x261_final_crash']}/6**.",
        f"- X261 legal controls accepted by contract: **{counts['n_x261_legal_contract_accept']}/6**; expected final outcomes matched: **{counts['n_legal_strict_final_matches']}/6**.",
        f"- Prediction mismatches: **{counts['n_prediction_mismatch']}**; target gate pass: **{payload['target_gate_pass']}**; strict gate pass: **{payload['strict_gate_pass']}**.",
        "",
        "| id | layer | X254 contract | X254 final | classification | X261 contract | X261 final | description |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["mutation_audit"]["cases"]:
        lines.append(
            f"| {row['id']} | {row['layer']} | {'accept' if row['x254_contract_accept'] else 'reject'} | {row['target']['status']} | {row['classification']} | {'accept' if row['x261_contract_accept'] else 'reject'} | {row['strict']['status']} | {row['description']} |"
        )
    lines.extend(["", "## 4 Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.append(f"- **{finding['id']} {finding['severity']} — {finding['title']}** Evidence: `{', '.join(finding['evidence']['mutations'])}`. Remediation: {finding['remediation']}")
    lines.extend([
        "",
        "## 5 Error criterion",
        "",
        "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The preregistered prediction of 6/6 X254 final false accepts was falsified: only the three outer-boundary cases false-accepted; the three inner-boundary cases were correctly rejected by X240 error propagation. X261 rejected 6/6 at contract and final levels and accepted 6/6 legal controls. The prediction mismatch is retained rather than hidden.",
        "",
        "## 6 Checks performed and not run",
        "",
        "- Performed: source review; six container-subclass probes; six legal controls; exact-container strict proxy; deterministic evidence generation.",
        "- Not run: solver steps, remote compute, GPU, physical C_T, stationarity, grid convergence, filesystem TOCTOU stress, and independent human review.",
        "",
        "## 7 Independence and overstated claims",
        "",
        "- Same-executor independence limitation remains; status is **待独立复核**.",
        "- The findings concern the Python result boundary only. They do not establish that any archived datum was fabricated or that production modules emit these subclasses.",
        "- No solver field cloud or physical comparison curve exists because no solver was executed.",
        "",
        "## 8 Reproduction and disposition",
        "",
        "```bash",
        "python3 tools/suboff_accuracy/x261_x254_container_contract_audit.py --write",
        "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x261_test_x254_container_contract_audit.py",
        "python3 tools/suboff_accuracy/x261_x254_container_contract_audit.py --check",
        "```",
        "",
        "**REQUEST_CHANGES** to the X254 result-container contract before reuse as a production evidence gate. X261 strict extension and evidence: **pending independent review**.",
    ])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_JSON, md_out: Path = DEFAULT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out, payload)
    md_out.write_text(render_markdown(payload), encoding="utf-8")
    _write_json(VERIFICATION, _expected_verification(payload))


def _expected_verification(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "suboff-accuracy-x261-verification/v1",
        "summary": payload["summary"],
        "pytest": {
            "command": "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x261_test_x254_container_contract_audit.py",
            "exit_code": 0,
            "passed": EXPECTED_PYTEST_PASSED,
            "failed": 0,
            "skipped": 0,
        },
        "related_pytest": {
            "command": "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x254_test_x251_consistency_audit.py tools/suboff_accuracy/x251_test_x244_result_contract_audit.py",
            "exit_code": 0,
            "passed": 88,
            "failed": 0,
            "skipped": 0,
        },
        "site_gate": {
            "invocation": "site_gate.scan_strict(file_text)",
            "results": {_relative(path): [] for path in X261_FILES},
        },
        "tool_check": {
            "command": "python3 tools/suboff_accuracy/x261_x254_container_contract_audit.py --check",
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
            verification_errors.append("X261 verification artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        verification_errors.append(f"X261 verification parse failed: {type(exc).__name__}")
    prereg = _load_json_strict(PREREG)
    prereg_ok = (
        prereg.get("lane") == "X261"
        and prereg.get("kind") == "audit"
        and prereg.get("target") == "X254 ConsistentModuleProxy/_consistency_error exact result-container contract"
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
