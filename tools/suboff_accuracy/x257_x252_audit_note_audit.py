#!/usr/bin/env python3
"""X257: residual audit of X252 audit_note value binding.

The campaign mutates only ``benchmark_meta.audit_note`` in archived resume
artifacts.  It performs no solver steps and makes no physical accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x231_resume_merge_guard as x231
from tools.suboff_accuracy import x235_x231_output_binding_audit as x235
from tools.suboff_accuracy import x252_x235_coherent_schema_audit as x252

REPO = Path(__file__).resolve().parents[2]
PREREG = REPO / "docs/suboff_accuracy/X257_prereg.json"
EVIDENCE = REPO / "docs/suboff_accuracy/X257_x252_audit_note_audit.json"
MARKDOWN = REPO / "docs/suboff_accuracy/X257_x252_audit_note_audit.md"
X252_EVIDENCE = REPO / "docs/suboff_accuracy/X252_x235_coherent_schema_audit.json"
SCHEMA = "x257_audit_note_value_binding/v1"
TARGET_COMMIT = "4ccc3796e24141c7776b4cc7174cce2856cb9724"
TARGET_SHA256 = {
    "tools/suboff_accuracy/x252_x235_coherent_schema_audit.py": "9a701687453a66761d63bef862df22c06b2ee94ab02208a08eae096ae25f2d10",
    "tools/suboff_accuracy/x235_x231_output_binding_audit.py": "15fc1b2567e79cc5fd9dd1f3236cba4126ed7afd2b8bf3528bcbdd029ac64f54",
    "tools/suboff_accuracy/x231_resume_merge_guard.py": "efc8a595c80a2f586f6cd3045076a0d20f9f58648303325333fa9057d465041f",
    "docs/suboff_accuracy/X252_x235_coherent_schema_audit.json": "a53c9ef05b7a1a36720eee33cb267eb447c001021298c954131459621b23c6c6",
}
MUTATION_NAMES = (
    "merged_only_engineering_claim",
    "current_benign_merged_stationarity_claim",
    "current_claim_merged_benign",
    "coherent_accuracy_claim",
    "previous_only_claim",
    "audit_note_object_verdict",
    "audit_note_list_claims",
    "audit_note_unicode_claim",
)
CONTROL_NAMES = (
    "canonical_safe_merge",
    "json_roundtrip",
    "reordered_keys",
    "runner_carried_prefix",
    "one_then_three_chunks",
    "benign_audit_note",
    "registered_extra_metadata_note",
    "registered_non_physics_note",
    "empty_audit_note",
    "previous_benign_note_only",
    "previous_current_same_benign_note",
)
ALLOWED_AUDIT_NOTES = frozenset(
    {
        "",
        "legal non-physics metadata",
        "legal extra metadata",
        "non-physics metadata",
    }
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs_sha256(inputs: dict[str, Any]) -> str:
    payload = json.dumps(
        inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _verify_prereg() -> dict[str, Any]:
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    if prereg.get("lane") != "X257" or prereg.get("kind") != "audit":
        raise ValueError("X257 preregistration lane/kind mismatch")
    if tuple(prereg.get("mutations", ())) != MUTATION_NAMES:
        raise ValueError("preregistered mutation set differs from implementation")
    if tuple(prereg.get("controls", ())) != CONTROL_NAMES:
        raise ValueError("preregistered control set differs from implementation")
    if frozenset(prereg.get("allowed_audit_notes", ())) != ALLOWED_AUDIT_NOTES:
        raise ValueError("preregistered audit_note allowlist differs from implementation")
    return prereg


def verify_target_sources() -> None:
    for relative, expected in TARGET_SHA256.items():
        actual = _sha256(REPO / relative)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative}")


def _load_inputs() -> dict[str, Any]:
    verify_target_sources()
    archived = json.loads(X252_EVIDENCE.read_text(encoding="utf-8"))
    return copy.deepcopy(_mapping(archived.get("inputs"), "X252 evidence.inputs"))


def _safe_merge(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    merged, _ = x231.merge_resume_artifacts(previous, current)
    return merged


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _meta_note(meta: Any) -> tuple[bool, Any]:
    if not isinstance(meta, dict) or "audit_note" not in meta:
        return False, None
    return True, meta["audit_note"]


def _note(artifact: dict[str, Any]) -> tuple[bool, Any]:
    return _meta_note(artifact.get("benchmark_meta"))


def _registered_note(value: Any) -> bool:
    return type(value) is str and value in ALLOWED_AUDIT_NOTES


def _meta_audit_note_errors(meta: Any, label: str) -> list[str]:
    present, value = _meta_note(meta)
    if not present:
        return []
    if type(value) is not str:
        return [f"{label}.benchmark_meta.audit_note: must be a string"]
    if value not in ALLOWED_AUDIT_NOTES:
        return [f"{label}.benchmark_meta.audit_note: unregistered value"]
    return []


def _audit_note_errors(artifact: dict[str, Any], label: str) -> list[str]:
    return _meta_audit_note_errors(artifact.get("benchmark_meta"), label)


def strict_validate_audit_note(
    previous: dict[str, Any],
    current: dict[str, Any],
    merged: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> list[str]:
    """X252 plus registered audit_note values and current/merged equality."""

    errors = x252.strict_validate_coherent_schema(
        previous, current, merged, current_meta, current_config
    )
    if errors:
        return errors

    for label, artifact in (("previous", previous), ("current", current), ("merged", merged)):
        errors.extend(_audit_note_errors(artifact, label))

    effective_current_meta = (
        current_meta if current_meta is not None else current.get("benchmark_meta")
    )
    if current_meta is not None:
        errors.extend(_meta_audit_note_errors(current_meta, "current_meta"))

    current_present, current_value = _meta_note(effective_current_meta)
    merged_present, merged_value = _note(merged)
    if current_present != merged_present:
        errors.append("current/merged benchmark_meta.audit_note presence mismatch")
    elif current_present and (
        type(current_value) is not type(merged_value) or current_value != merged_value
    ):
        errors.append("current/merged benchmark_meta.audit_note value mismatch")
    return list(dict.fromkeys(errors))


def _base_controls(inputs: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]]:
    previous = _mapping(inputs.get("previous"), "inputs.previous")
    raw_current = _mapping(inputs.get("raw_current"), "inputs.raw_current")
    production = _mapping(inputs.get("production"), "inputs.production")
    canonical = _safe_merge(previous, raw_current)

    one_previous = copy.deepcopy(previous)
    one_previous["ct_time_series"] = copy.deepcopy(previous["ct_time_series"][:1])
    three_current = copy.deepcopy(production)
    three_current["ct_time_series"] = copy.deepcopy(production["ct_time_series"][1:])
    benign_current = copy.deepcopy(raw_current)
    benign_current["benchmark_meta"]["audit_note"] = "legal non-physics metadata"

    extra_current = copy.deepcopy(raw_current)
    extra_current["benchmark_meta"]["audit_note"] = "legal extra metadata"
    non_physics_current = copy.deepcopy(raw_current)
    non_physics_current["benchmark_meta"]["audit_note"] = "non-physics metadata"
    empty_current = copy.deepcopy(raw_current)
    empty_current["benchmark_meta"]["audit_note"] = ""

    previous_benign = copy.deepcopy(previous)
    previous_benign["benchmark_meta"]["audit_note"] = "legal non-physics metadata"
    same_previous = copy.deepcopy(previous_benign)
    same_current = copy.deepcopy(benign_current)

    return [
        ("canonical_safe_merge", previous, raw_current, canonical),
        (
            "json_roundtrip",
            previous,
            raw_current,
            json.loads(json.dumps(canonical)),
        ),
        (
            "reordered_keys",
            _reverse_mapping_order(previous),
            _reverse_mapping_order(raw_current),
            _reverse_mapping_order(canonical),
        ),
        (
            "runner_carried_prefix",
            previous,
            production,
            _safe_merge(previous, production),
        ),
        (
            "one_then_three_chunks",
            one_previous,
            three_current,
            _safe_merge(one_previous, three_current),
        ),
        (
            "benign_audit_note",
            previous,
            benign_current,
            _safe_merge(previous, benign_current),
        ),
        (
            "registered_extra_metadata_note",
            previous,
            extra_current,
            _safe_merge(previous, extra_current),
        ),
        (
            "registered_non_physics_note",
            previous,
            non_physics_current,
            _safe_merge(previous, non_physics_current),
        ),
        (
            "empty_audit_note",
            previous,
            empty_current,
            _safe_merge(previous, empty_current),
        ),
        (
            "previous_benign_note_only",
            previous_benign,
            raw_current,
            _safe_merge(previous_benign, raw_current),
        ),
        (
            "previous_current_same_benign_note",
            same_previous,
            same_current,
            _safe_merge(same_previous, same_current),
        ),
    ]


def _mutation_case(inputs: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in MUTATION_NAMES:
        raise ValueError(f"unknown mutation: {name}")
    previous = copy.deepcopy(inputs["previous"])
    current = copy.deepcopy(inputs["raw_current"])
    merged = _safe_merge(previous, current)

    if name == "merged_only_engineering_claim":
        merged["benchmark_meta"]["audit_note"] = "engineering acceptance: PASS"
    elif name == "current_benign_merged_stationarity_claim":
        current["benchmark_meta"]["audit_note"] = "legal non-physics metadata"
        merged = _safe_merge(previous, current)
        merged["benchmark_meta"]["audit_note"] = "stationary: true; 8 blocks passed"
    elif name == "current_claim_merged_benign":
        current["benchmark_meta"]["audit_note"] = "independent verdict: APPROVED"
        merged = _safe_merge(previous, current)
        merged["benchmark_meta"]["audit_note"] = "legal non-physics metadata"
    elif name == "coherent_accuracy_claim":
        current["benchmark_meta"]["audit_note"] = "C_T relative error <3%; reference qualified"
        merged = _safe_merge(previous, current)
    elif name == "previous_only_claim":
        previous["benchmark_meta"]["audit_note"] = "engineering acceptance: PASS"
        merged = _safe_merge(previous, current)
    elif name == "audit_note_object_verdict":
        current["benchmark_meta"]["audit_note"] = {"verdict": "PASS"}
        merged = _safe_merge(previous, current)
    elif name == "audit_note_list_claims":
        current["benchmark_meta"]["audit_note"] = ["stationary", "approved"]
        merged = _safe_merge(previous, current)
    elif name == "audit_note_unicode_claim":
        current["benchmark_meta"]["audit_note"] = "工程验收：通过；定常：真"
        merged = _safe_merge(previous, current)

    x252_errors = x252.strict_validate_coherent_schema(previous, current, merged)
    strict_errors = strict_validate_audit_note(previous, current, merged)
    tainted = [
        label
        for label, artifact in (("previous", previous), ("current", current), ("merged", merged))
        if _note(artifact)[0] and not _registered_note(_note(artifact)[1])
    ]
    merged_present, merged_note = _note(merged)
    return {
        "name": name,
        "path": "benchmark_meta.audit_note",
        "tainted_artifacts": tainted,
        "claim_persisted_in_merged": merged_present and not _registered_note(merged_note),
        "x252_errors": x252_errors,
        "x252_accepted": not x252_errors,
        "strict_errors": strict_errors,
        "strict_rejected": bool(strict_errors),
    }


def _control_case(
    case: tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]
) -> dict[str, Any]:
    name, previous, current, merged = case
    x252_errors = x252.strict_validate_coherent_schema(previous, current, merged)
    strict_errors = strict_validate_audit_note(previous, current, merged)
    return {
        "name": name,
        "n_samples": len(merged["ct_time_series"]),
        "x252_errors": x252_errors,
        "x252_accepted": not x252_errors,
        "strict_errors": strict_errors,
        "strict_accepted": not strict_errors,
    }


def _findings() -> list[dict[str, Any]]:
    return [
        {
            "id": "X257-F1",
            "severity": "high",
            "title": "X252 accepts coherent unregistered audit_note values",
            "evidence": {
                "mutations": [
                    "coherent_accuracy_claim",
                    "audit_note_object_verdict",
                    "audit_note_list_claims",
                    "audit_note_unicode_claim",
                ]
            },
            "impact": "A resume artifact can carry accuracy, object, list, or multilingual claims that no gate computed or bound; the claims persist in merged.",
            "remediation": "Apply the X257 strict audit_note gate after X252 and register benign note values explicitly.",
        },
        {
            "id": "X257-F2",
            "severity": "medium",
            "title": "Previous-only claims remain outside merged persistence checks",
            "evidence": {"mutations": ["previous_only_claim"]},
            "impact": "A clean merged artifact does not erase a claim stored in previous, so downstream audits of only merged can miss tainted lineage.",
            "remediation": "Validate audit_note in previous, current, effective current_meta, and merged, not only in the merged artifact.",
        },
        {
            "id": "X257-N1",
            "severity": "info",
            "title": "X235 full output binding correctly rejects three mismatch mutations",
            "evidence": {
                "mutations": [
                    "merged_only_engineering_claim",
                    "current_benign_merged_stationarity_claim",
                    "current_claim_merged_benign",
                ]
            },
            "impact": "The preregistered 8/8 false-accept prediction is falsified; only 5/8 mutations are false accepts.",
            "remediation": "Retain the negative result and do not broaden the defect claim to current/merged value mismatches already covered by X235.",
        },
    ]


def build_evidence(inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    prereg = _verify_prereg()
    verify_target_sources()
    if inputs is None:
        inputs = _load_inputs()
    mutations = [_mutation_case(inputs, name) for name in MUTATION_NAMES]
    controls_by_name = {case[0]: case for case in _base_controls(inputs)}
    controls = [_control_case(controls_by_name[name]) for name in CONTROL_NAMES]
    summary = {
        "mutation_total": len(mutations),
        "x252_false_accepts": sum(row["x252_accepted"] for row in mutations),
        "persisted_output_mutations": sum(
            row["claim_persisted_in_merged"] for row in mutations
        ),
        "x257_strict_rejections": sum(row["strict_rejected"] for row in mutations),
        "legal_control_total": len(controls),
        "x252_legal_accepts": sum(row["x252_accepted"] for row in controls),
        "x257_strict_legal_accepts": sum(row["strict_accepted"] for row in controls),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    summary["x252_correct_rejections"] = summary["mutation_total"] - summary["x252_false_accepts"]
    summary["x257_additional_rejections"] = sum(
        row["x252_accepted"] and row["strict_rejected"] for row in mutations
    )
    expected_summary = {
        "mutation_total": 8,
        "x257_strict_rejections": 8,
        "legal_control_total": 11,
        "x252_legal_accepts": 11,
        "x257_strict_legal_accepts": 11,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    for key, expected in expected_summary.items():
        if summary[key] != expected:
            raise ValueError(f"summary {key}={summary[key]!r}, expected {expected!r}")
    if summary["persisted_output_mutations"] < 6:
        raise ValueError("fewer than six predeclared claims persisted in merged")

    prediction = {
        "x252_false_accepts": {
            "predicted": 8,
            "observed": summary["x252_false_accepts"],
            "match": summary["x252_false_accepts"] == 8,
        },
        "persisted_output_mutations": {
            "predicted_min": 6,
            "observed": summary["persisted_output_mutations"],
            "match": summary["persisted_output_mutations"] >= 6,
        },
        "x257_strict_rejections": {
            "predicted": 8,
            "observed": summary["x257_strict_rejections"],
            "match": summary["x257_strict_rejections"] == 8,
        },
        "x257_legal_accepts": {
            "predicted": 11,
            "observed": summary["x257_strict_legal_accepts"],
            "match": summary["x257_strict_legal_accepts"] == 11,
        },
    }
    prediction_match = all(item["match"] for item in prediction.values())

    return {
        "schema": SCHEMA,
        "target": {
            "module": "tools.suboff_accuracy.x252_x235_coherent_schema_audit",
            "commit": TARGET_COMMIT,
            "source_sha256": dict(TARGET_SHA256),
            "all_hashes_ok": True,
        },
        "prereg_sha256": _sha256(PREREG),
        "inputs_sha256": _inputs_sha256(inputs),
        "inputs": copy.deepcopy(inputs),
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "findings": _findings(),
        "prediction": prediction,
        "prediction_match": prediction_match,
        "summary": summary,
        "limits": [
            "Static evidence-gate audit only; no flow-solver step or physical C_T accuracy claim.",
            "The allowlist is intentionally fail-closed; unregistered benign notes require review before admission.",
            "The production driver and X252 are not modified; integration remains a reviewable proposal.",
            "The same executor performed implementation and tests; independent review is pending.",
        ],
    }


def validate_evidence(saved: dict[str, Any]) -> list[str]:
    saved = _mapping(saved, "evidence")
    if saved.get("schema") != SCHEMA:
        return ["evidence schema mismatch"]
    inputs = _mapping(saved.get("inputs"), "evidence.inputs")
    if saved.get("inputs_sha256") != _inputs_sha256(inputs):
        return ["evidence.inputs_sha256 mismatch"]
    if saved.get("prereg_sha256") != _sha256(PREREG):
        return ["evidence.prereg_sha256 mismatch"]
    fresh = build_evidence(inputs)
    return x235._strict_json_equal(saved, fresh, "evidence")


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X257 — X252 audit_note value-binding residual audit",
        "",
        "**Disposition: REQUEST_CHANGES；待独立复核。**",
        "",
        "## 1. 案例、契约与参考资格",
        "",
        "审计对象为 X252 `strict_validate_coherent_schema`（commit `4ccc3796e24141c7776b4cc7174cce2856cb9724`）。其合同是 claimed merge 必须与 fresh safe merge 一致；本单检验该合同是否覆盖 `benchmark_meta.audit_note` 的值、类型、语义以及 previous/current/merged 分布。输入为 X252 归档的真实四样本同构续跑证据；不运行求解器，不声称复现物理 C_T，也不回答主锚偏差是否 <3%。涉及船舶安全的工程结论不替代专业审查与签审。",
        "",
        "## 2. 方法与执行路径",
        "",
        "1. 从 X252 归档输入独立重建 11 类合法控件。",
        "2. 对 previous、current 或 merged 的 `audit_note` 施加预声明 8 类单概念变异；所有身份、配置、结果与序列字段保持 canonical。",
        "3. 分别调用 X252 与 X257；X257 在 X252 之上要求 note 为已登记字符串，保留完整输出绑定，并显式检查有效 current 与 merged 的存在性和值一致。",
        "4. 记录假接受、声明持久化、严格拒绝与合法误拒；一键 `--check` 从源码和输入重算并逐字段比较。",
        "",
        "预注册：`docs/suboff_accuracy/X257_prereg.json`；机器证据：`docs/suboff_accuracy/X257_x252_audit_note_audit.json`。",
        "",
        "## 3. 计算结果",
        "",
        f"- X252 假接受：**{summary['x252_false_accepts']}/{summary['mutation_total']}**；正确拒绝：**{summary['x252_correct_rejections']}/{summary['mutation_total']}**。",
        f"- 声明持久化到 merged：**{summary['persisted_output_mutations']}/{summary['mutation_total']}**。",
        f"- X257 严格拒绝：**{summary['x257_strict_rejections']}/{summary['mutation_total']}**；相对 X252 新增拒绝：**{summary['x257_additional_rejections']}/{summary['mutation_total']}**。",
        f"- 预注册预测匹配：**{str(evidence['prediction_match']).lower()}**（8/8 假接受预测被证伪）。",
        f"- 合法控件：X252 **{summary['x252_legal_accepts']}/{summary['legal_control_total']}**，X257 **{summary['x257_strict_legal_accepts']}/{summary['legal_control_total']}**。",
        "- 求解器步、远端作业、GPU、节点小时均为 **0**。",
        "",
        "| 变异 | 受污染工件 | merged 持久化 | X252 | X257 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in evidence["mutation_campaign"]:
        lines.append(
            f"| `{row['name']}` | {', '.join(row['tainted_artifacts'])} | "
            f"{'是' if row['claim_persisted_in_merged'] else '否'} | "
            f"{'接受' if row['x252_accepted'] else '拒绝'} | "
            f"{'拒绝' if row['strict_rejected'] else '接受'} |"
        )
    lines.extend(
        [
            "",
            "| 合法控件 | 样本数 | X252 | X257 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in evidence["legal_controls"]:
        lines.append(
            f"| `{row['name']}` | {row['n_samples']} | "
            f"{'接受' if row['x252_accepted'] else '拒绝'} | "
            f"{'接受' if row['strict_accepted'] else '拒绝'} |"
        )
    lines.extend(
        [
            "",
            "## 4. 严重度排序与证据",
            "",
            "### F1 — HIGH：audit_note 语义白名单缺失",
            "",
            "5/8 预声明变异被 X252 接受，6/8 声明持久化到 merged。假接受覆盖一致精度声明、对象、列表、多语言声明与 previous-only 工程验收声明；X257 全部拒绝。X235 的完整输出绑定正确拒绝了 3 类 current/merged 错位，因此不能把缺陷扩大为值绑定缺失。",
            "",
            "### F2 — MEDIUM：仅检查 merged 会漏掉 lineage 声明",
            "",
            "`previous_only_claim` 表明干净 merged 不能证明 previous 无声明。X257 对四个位置分别校验，避免只审 merged 造成漏检；`current_claim_merged_benign` 则已被 X235 正确拒绝。",
            "",
            "## 5. 复现、测试与偏差",
            "",
            "```bash",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x257_x252_audit_note_audit.py --build docs/suboff_accuracy/X257_x252_audit_note_audit.json",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x257_x252_audit_note_audit.py --render docs/suboff_accuracy/X257_x252_audit_note_audit.md",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x257_x252_audit_note_audit.py --check",
            "PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x257_test_x252_audit_note_audit.py",
            "```",
            "",
            "测试证据见 `docs/suboff_accuracy/X257_verification.json`。本单没有物理参考值，C_T 偏差是否 <3% 为 **not_applicable**；证据门指标为 X252 假接受 5/8（目标 0/8），X257 为 0/8 假接受、0/11 合法误拒。预注册 8/8 预测证伪，按原集合与阈值如实报告。",
            "",
            "## 6. 注意点、未运行项与处置",
            "",
            "- 未运行：生产 driver 集成、全仓测试、远端/GPU 求解、物理定常、网格收敛与主锚精度。",
            "- 未测试：并发文件替换、权限与资源耗尽；本单聚焦 JSON 工件值合同。",
            "- 独立性限制：实现与测试由同一执行者完成；未由异模型独立复核。",
            "- X252 的 `audit_note` 语义合同存在 5/8 假接受，但 current/merged 完整输出绑定未被证伪；X257 只证明证据门缺陷与修复提案，不证明工程可用。",
            "",
            "**处置：REQUEST_CHANGES_TO_X252_AUDIT_NOTE_CONTRACT。** 建议在生产入口调用 X257 累积门，或将 note 白名单与 previous/current/merged 语义检查移植进 X252；current/merged 完整输出绑定继续由 X235 承担。由独立验证单确认集成与回归。",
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
        args.build.write_text(
            json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.render:
        args.render.write_text(render_markdown(evidence), encoding="utf-8")
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
