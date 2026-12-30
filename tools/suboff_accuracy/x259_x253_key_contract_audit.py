from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x253_x249_delegate_result_audit as x253

REPO = Path(__file__).resolve().parents[2]
PREREG = REPO / "docs/suboff_accuracy/X259_prereg.json"
EVIDENCE = REPO / "docs/suboff_accuracy/X259_x253_key_contract_audit.json"
MARKDOWN = REPO / "docs/suboff_accuracy/X259_x253_key_contract_audit.md"
SCHEMA = "tensorlbm.suboff_accuracy.x259-key-contract-audit/v1"
TARGET_COMMIT = "bf239b5a13ada2e5eefefcf5c20b83de9be46490"
TARGET_SHA256 = {
    "tools/suboff_accuracy/x253_x249_delegate_result_audit.py": "b7208ac4068b2e33dfe98e5bc142dcb5044e3a0cac6fbd710ee521f8d8ee3f66",
    "tools/suboff_accuracy/x253_test_x249_delegate_result_audit.py": "e3425bc40f5819eb41498a4b376673c6671d78efab70675055d18173d78631ad",
    "docs/suboff_accuracy/X253_x249_delegate_result_audit.json": "a063793c4ab83bcb1d9a686ecaac2444164793129601332287f5dd9e07c1b352",
    "docs/suboff_accuracy/X253_prereg.json": "bc57a4b0cc3c334dff1850868769593218b73410bd066645a74e5c1a0270045c",
}
MUTATION_NAMES = (
    "extra_str_int",
    "extra_int_none",
    "extra_str_none",
    "extra_bytes_str",
    "extra_tuple_str",
    "missing_plus_str_int",
    "extra_bool_str",
    "extra_float_str",
)
CONTROL_NAMES = (
    "canonical_accept",
    "canonical_reject",
    "unicode_reject",
    "zero_checks_reject",
    "reordered_keys",
    "json_roundtrip",
)
RESULT_KEYS = frozenset({"ok", "errors", "n_independent_checks"})
VALID_UTC = x253.VALID_UTC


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
    if prereg.get("lane") != "X259" or prereg.get("kind") != "audit":
        raise ValueError("X259 preregistration lane/kind mismatch")
    if tuple(prereg.get("mutations", ())) != MUTATION_NAMES:
        raise ValueError("preregistered mutation set differs from implementation")
    if tuple(prereg.get("controls", ())) != CONTROL_NAMES:
        raise ValueError("preregistered control set differs from implementation")
    return prereg


def _canonical_accept() -> dict[str, Any]:
    return {"ok": True, "errors": [], "n_independent_checks": 1}


def _mutation_result(name: str) -> dict[Any, Any]:
    result: dict[Any, Any] = _canonical_accept()
    if name == "extra_str_int":
        result["extra"] = 1
        result[2] = "integer key"
    elif name == "extra_int_none":
        result[2] = "integer key"
        result[None] = "none key"
    elif name == "extra_str_none":
        result["extra"] = 1
        result[None] = "none key"
    elif name == "extra_bytes_str":
        result[b"extra"] = 1
        result["extra"] = 2
    elif name == "extra_tuple_str":
        result[(1, 2)] = 1
        result["extra"] = 2
    elif name == "missing_plus_str_int":
        result.pop("n_independent_checks")
        result["extra"] = 1
        result[2] = "integer key"
    elif name == "extra_bool_str":
        result[True] = 1
        result["extra"] = 2
    elif name == "extra_float_str":
        result[1.5] = 1
        result["extra"] = 2
    else:  # pragma: no cover - guarded by preregistration tests
        raise ValueError(f"unknown mutation: {name}")
    return result


def _control_result(name: str) -> dict[str, Any]:
    controls: dict[str, dict[str, Any]] = {
        "canonical_accept": {"ok": True, "errors": [], "n_independent_checks": 3},
        "canonical_reject": {"ok": False, "errors": ["denied"], "n_independent_checks": 3},
        "unicode_reject": {"ok": False, "errors": ["拒绝：证据不足"], "n_independent_checks": 2},
        "zero_checks_reject": {
            "ok": False,
            "errors": ["no checks performed"],
            "n_independent_checks": 0,
        },
        "reordered_keys": {
            "n_independent_checks": 2,
            "errors": [],
            "ok": True,
        },
        "json_roundtrip": json.loads(
            json.dumps({"ok": True, "errors": [], "n_independent_checks": 2})
        ),
    }
    try:
        return copy.deepcopy(controls[name])
    except KeyError as exc:  # pragma: no cover - guarded by preregistration tests
        raise ValueError(f"unknown control: {name}") from exc


def _typed_keys(result: dict[Any, Any]) -> list[dict[str, str]]:
    rows = [
        {"type": type(key).__name__, "repr": repr(key)}
        for key in result
    ]
    return sorted(rows, key=lambda row: (row["type"], row["repr"]))


def _display_extra_keys(keys: set[Any]) -> list[str]:
    if all(type(key) is str for key in keys):
        return sorted(keys)
    counts: dict[str, int] = {}
    for key in keys:
        name = type(key).__name__
        counts[name] = counts.get(name, 0) + 1
    return [f"<{name}>x{counts[name]}" for name in sorted(counts)]


def strict_result_errors(result: Any) -> list[str]:
    """Return contract errors without coercing fields or sorting raw keys."""

    if type(result) is not dict:
        return ["delegate result must be an exact object"]
    errors: list[str] = []
    keys = set(result)
    if any(type(key) is not str for key in keys):
        errors.append("delegate result keys must be strings")
    missing = sorted(RESULT_KEYS - keys)
    extra = keys - RESULT_KEYS
    if missing or extra:
        errors.append(
            "delegate result keys differ: "
            f"missing={missing}, extra={_display_extra_keys(extra)}"
        )
    ok = result.get("ok")
    reason_list = result.get("errors")
    if type(ok) is not bool:
        errors.append("delegate result.ok must be a boolean")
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
    """Validate the anchor and delegate result with structured failure paths."""

    repo_root = Path(repo_root)
    if expected_generated_utc is None:
        return {
            "ok": False,
            "errors": ["expected_generated_utc is required; report/evidence-derived anchors are refused"],
            "n_independent_checks": 1,
        }
    anchor_error = x253.x249._utc_error(expected_generated_utc)
    if anchor_error:
        return {
            "ok": False,
            "errors": [f"expected_generated_utc: {anchor_error}"],
            "n_independent_checks": 1,
        }
    delegate = x154_module or x253.x249._load_module(
        "_x259_x154_gate", Path(__file__).resolve().parents[2] / x253.x249.X154_TOOL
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
    try:
        contract_errors = strict_result_errors(raw)
    except Exception as exc:  # defense in depth for exotic mapping implementations
        return {
            "ok": False,
            "errors": [
                f"result contract raised {type(exc).__name__}: "
                + str(exc).replace(str(repo_root), "<audit-root>")
            ],
            "n_independent_checks": 1,
        }
    if contract_errors:
        return {"ok": False, "errors": contract_errors, "n_independent_checks": 1}
    return {
        "ok": raw["ok"],
        "errors": _sanitize_errors(raw["errors"], repo_root, REPO),
        "n_independent_checks": raw["n_independent_checks"],
    }


def _evaluate_x253_contract(raw: dict[Any, Any]) -> dict[str, Any]:
    try:
        errors = x253.strict_result_errors(raw)
    except Exception as exc:
        return {
            "crashed": True,
            "exception_type": type(exc).__name__,
            "errors": [],
            "rejected": False,
            "false_accept": False,
        }
    return {
        "crashed": False,
        "exception_type": None,
        "errors": errors,
        "rejected": bool(errors),
        "false_accept": not errors,
    }


def _evaluate_x253_validate(raw: dict[Any, Any]) -> dict[str, Any]:
    try:
        result = x253.strict_validate(
            REPO,
            expected_generated_utc=VALID_UTC,
            x154_module=_Delegate(raw),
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


def _evaluate_x259(raw: dict[Any, Any]) -> dict[str, Any]:
    try:
        errors = strict_result_errors(raw)
        result = strict_validate(
            REPO,
            expected_generated_utc=VALID_UTC,
            x154_module=_Delegate(raw),
        )
    except Exception as exc:
        return {
            "crashed": True,
            "exception_type": type(exc).__name__,
            "errors": [],
            "rejected": False,
            "accepted": False,
            "result": None,
        }
    return {
        "crashed": False,
        "exception_type": None,
        "errors": errors,
        "rejected": bool(errors),
        "accepted": not errors,
        "result_ok": result["ok"],
        "result": result,
    }


def _evaluate_mutation(name: str) -> dict[str, Any]:
    raw = _mutation_result(name)
    contract = _evaluate_x253_contract(raw)
    validate = _evaluate_x253_validate(raw)
    hardened = _evaluate_x259(raw)
    return {
        "name": name,
        "typed_keys": _typed_keys(raw),
        "x253_contract": contract,
        "x253_validate": validate,
        "x253_crashed": contract["crashed"] or validate["crashed"],
        "x253_false_accept": contract["false_accept"] or validate["false_accept"],
        "x259": hardened,
        "x259_rejected": hardened["rejected"],
        "x259_crashed": hardened["crashed"],
    }


def _evaluate_control(name: str) -> dict[str, Any]:
    raw = _control_result(name)
    contract = _evaluate_x253_contract(raw)
    validate = _evaluate_x253_validate(raw)
    hardened = _evaluate_x259(raw)
    return {
        "name": name,
        "x253_contract": contract,
        "x253_validate": validate,
        "x253_accepted": (
            not contract["crashed"]
            and not contract["rejected"]
            and not validate["crashed"]
        ),
        "x259": hardened,
        "x259_accepted": hardened["accepted"],
    }


def build_evidence() -> dict[str, Any]:
    verify_target_sources()
    prereg = _verify_prereg()
    mutations = [_evaluate_mutation(name) for name in MUTATION_NAMES]
    controls = [_evaluate_control(name) for name in CONTROL_NAMES]
    summary = {
        "mutation_total": len(mutations),
        "x253_contract_crashes": sum(
            row["x253_contract"]["crashed"] for row in mutations
        ),
        "x253_validate_crashes": sum(
            row["x253_validate"]["crashed"] for row in mutations
        ),
        "x253_crashes": sum(row["x253_crashed"] for row in mutations),
        "x253_false_accepts": sum(row["x253_false_accept"] for row in mutations),
        "x259_rejections": sum(row["x259_rejected"] for row in mutations),
        "x259_crashes": sum(row["x259_crashed"] for row in mutations),
        "legal_control_total": len(controls),
        "x253_legal_accepts": sum(row["x253_accepted"] for row in controls),
        "x259_legal_accepts": sum(row["x259_accepted"] for row in controls),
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
            "The delegate is injected to isolate the result-key contract; production provenance files are not modified.",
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
        "# X259 — X253 delegate-result key contract audit",
        "",
        "**Disposition: REQUEST_CHANGES；待独立复核。**",
        "",
        "## 1. Case, contract, and reference qualification",
        "",
        "X253 的严格结果合同要求精确三键对象，但其额外键诊断直接对原始键集合调用 `sorted`。当额外键含混合 Python 类型时，比较操作抛出 `TypeError`；`strict_validate` 又只捕获 delegate 调用异常，不捕获合同校验异常。本单只审计结果对象键集鲁棒性，不涉及物理 C_T 基准，因此物理误差 `<3%` 为 **not_applicable**。",
        "",
        "## 2. Method and execution path",
        "",
        "1. 绑定 X253 源码、测试与归档证据的 SHA-256。",
        "2. 在 canonical 结果上只改变 object-key 集合，执行 8 个预声明单概念变异。",
        "3. 分别调用 X253 `strict_result_errors` 与 `strict_validate`，记录结构化拒绝、假接受或崩溃。",
        "4. X259 先要求精确 `dict` 与字符串键，再仅对类型名/字符串显示值排序，从而避免原始键比较。",
        "5. 检查 6 个合法控件并提供一键证据复跑。",
        "",
        "## 3. Results",
        "",
        f"- X253 contract crashes: **{summary['x253_contract_crashes']}/{summary['mutation_total']}**.",
        f"- X253 validate crashes: **{summary['x253_validate_crashes']}/{summary['mutation_total']}**.",
        f"- X253 any-path crashes: **{summary['x253_crashes']}/{summary['mutation_total']}**; false accepts: **{summary['x253_false_accepts']}/{summary['mutation_total']}**.",
        f"- X259 structured rejections: **{summary['x259_rejections']}/{summary['mutation_total']}**; crashes: **{summary['x259_crashes']}/{summary['mutation_total']}**.",
        f"- Legal controls: X253 accepted **{summary['x253_legal_accepts']}/{summary['legal_control_total']}**, X259 accepted **{summary['x259_legal_accepts']}/{summary['legal_control_total']}**.",
        "- Solver steps, remote jobs, GPU jobs, and node hours are all **0**.",
        "",
        "| mutation | X253 contract | X253 validate | X259 |",
        "|---|---|---|---|",
    ]
    for row in evidence["mutation_campaign"]:
        def outcome(value: dict[str, Any]) -> str:
            if value["crashed"]:
                return f"crash:{value['exception_type']}"
            if value.get("false_accept"):
                return "false accept"
            return "reject"

        lines.append(
            f"| `{row['name']}` | {outcome(row['x253_contract'])} | "
            f"{outcome(row['x253_validate'])} | "
            f"{'crash' if row['x259_crashed'] else ('reject' if row['x259_rejected'] else 'accept')} |"
        )
    lines.extend(
        [
            "",
            "| legal control | X253 accepted | X259 accepted |",
            "|---|---:|---:|",
        ]
    )
    for row in evidence["legal_controls"]:
        lines.append(
            f"| `{row['name']}` | {row['x253_accepted']} | {row['x259_accepted']} |"
        )
    lines.extend(
        [
            "",
            "## 4. Severity-ranked findings",
            "",
            "### F1 — MEDIUM: mixed-type extra keys crash both X253 entry points",
            "",
            "X253 在 `strict_result_errors` 中对 `set(result) - RESULT_KEYS` 直接调用 `sorted`。字符串与整数/None/bytes/tuple/布尔/浮点键混合时，Python 抛出 `TypeError`。`strict_validate` 的 `try` 仅包围 delegate 调用，因此同一异常从合同校验阶段逃逸。预声明 8 例全部复现；这是合同鲁棒性与流水线可用性缺陷，不是物理阻力误差。",
            "",
            "### F2 — LOW: error text depends on orderable raw keys",
            "",
            "即使额外键全部同属可排序类型，X253 的诊断也暴露原始键表示；混合类型下则无法生成诊断。X259 将非字符串额外键聚合为类型名与计数，不比较原始对象，保证确定性结构化拒绝。",
            "",
            "## 5. Error criterion and verification",
            "",
            "预声明接受标准为 X253 ≥4/8 崩溃且 0/8 假接受，X259 8/8 结构化拒绝且 0 崩溃，6/6 合法控件接受。实测值见表；没有实验 C_T 参考，物理误差 `<3%` 不适用。证据门指标是崩溃数与结构化拒绝数，不以测试通过替代工程验收。",
            "",
            "```bash",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x259_x253_key_contract_audit.py --build docs/suboff_accuracy/X259_x253_key_contract_audit.json",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x259_x253_key_contract_audit.py --check",
            "PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x259_test_x253_key_contract_audit.py",
            "```",
            "",
            "## 6. Limitations, checks not run, and disposition",
            "",
            "- Not run: production driver integration, full repository suite, solver steps, remote/GPU work, physical C_T, stationarity, grid convergence, and independent model review.",
            "- The injected delegate isolates the key contract; it does not claim that production X154 currently emits non-string keys.",
            "- Filesystem races, permissions, and resource exhaustion are outside this result-key audit.",
            "- Remediation: port X259's exact-dict/string-key checks and safe extra-key formatting into X253, or route callers through the X259 strict proxy. Integration remains pending independent verification.",
            "",
            "**处置：REQUEST_CHANGES_TO_X253_KEY_CONTRACT.**",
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
