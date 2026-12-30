"""X252: audit coherent current/merged schema injection against X235."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x231_resume_merge_guard as x231
from tools.suboff_accuracy import x235_x231_output_binding_audit as x235

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "tensorlbm.suboff_accuracy.x252-coherent-schema-audit/v1"
PREREG = REPO / "docs/suboff_accuracy/X252_prereg.json"
EVIDENCE = REPO / "docs/suboff_accuracy/X252_x235_coherent_schema_audit.json"
MARKDOWN = REPO / "docs/suboff_accuracy/X252_x235_coherent_schema_audit.md"
TARGET_COMMIT = "9a605ed6b"
TARGET_SHA256 = {
    "tools/suboff_accuracy/x235_x231_output_binding_audit.py": "15fc1b2567e79cc5fd9dd1f3236cba4126ed7afd2b8bf3528bcbdd029ac64f54",
    "tools/suboff_accuracy/x235_test_x231_output_binding_audit.py": "f92049b7c8bbb07aca03cf7b3b98a4aa9effc50af8a2c14c9b42c180b757b967",
    "docs/suboff_accuracy/X235_x231_output_binding_audit.json": "95d43d4a2a98175bfdc36f411cdfbd0770763d83a93577cd43063cc848b5e377",
    "docs/suboff_accuracy/X235_x231_output_binding_audit.md": "7ce693694aa4f57254861e909b1166651319a706f81f9f73d5ba4495e0eed23a",
    "docs/suboff_accuracy/X235_prereg.json": "b7e5e59189dfc2a0bc95ede8d6db99e6462039d37b82cc4b8f4b44dc3b8da824",
}
MUTATION_NAMES = (
    "coherent_top_level_approval",
    "coherent_top_level_verdict",
    "coherent_result_approval",
    "coherent_result_stationarity_claim",
    "coherent_result_reference_qualification",
    "coherent_config_verification",
    "coherent_chunk_approval",
    "coherent_chunk_verdict",
)
CONTROL_NAMES = (
    "canonical_safe_merge",
    "json_roundtrip",
    "reordered_keys",
    "runner_carried_prefix",
    "one_then_three_chunks",
    "benign_audit_note",
)
ARTIFACT_KEYS = frozenset(
    {
        "schema",
        "wall_traction_source_scheme",
        "benchmark_meta",
        "configuration",
        "result",
        "ct_time_series",
    }
)
RESULT_KEYS = frozenset(x231.SUMMARY_KEYS) | {"reference_area"}
CONFIG_KEYS = frozenset(x231.CONFIG_IDENTITY_KEYS) | {
    "steps",
    "resumed_from_step",
    "warmup_steps",
}
CHUNK_KEYS = frozenset({"resumed_from_step", "steps", "n_series"})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs_sha256(inputs: dict[str, Any]) -> str:
    payload = json.dumps(
        inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_target_sources() -> None:
    for relative, expected in TARGET_SHA256.items():
        actual = _sha256(REPO / relative)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative}")


def _verify_prereg() -> dict[str, Any]:
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    if prereg.get("lane") != "X252" or prereg.get("kind") != "audit":
        raise ValueError("X252 preregistration lane/kind mismatch")
    if tuple(prereg.get("mutations", ())) != MUTATION_NAMES:
        raise ValueError("preregistered mutation set differs from implementation")
    if tuple(prereg.get("controls", ())) != CONTROL_NAMES:
        raise ValueError("preregistered control set differs from implementation")
    return prereg


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _load_inputs() -> dict[str, Any]:
    verify_target_sources()
    archived = json.loads(
        (REPO / "docs/suboff_accuracy/X235_x231_output_binding_audit.json").read_text(
            encoding="utf-8"
        )
    )
    return copy.deepcopy(_mapping(archived.get("inputs"), "X235 evidence.inputs"))


def _safe_merge(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    merged, _ = x231.merge_resume_artifacts(previous, current)
    return merged


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _control_cases(inputs: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]]:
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
    ]


def _mutate_current(current: dict[str, Any], name: str) -> tuple[dict[str, Any], tuple[Any, ...], Any]:
    mutated = copy.deepcopy(current)
    if name == "coherent_top_level_approval":
        path = ("engineering_acceptance",)
        after: Any = "PASS"
        mutated[path[0]] = after
    elif name == "coherent_top_level_verdict":
        path = ("independent_verdict",)
        after = "PASS"
        mutated[path[0]] = after
    elif name == "coherent_result_approval":
        path = ("result", "engineering_approved")
        after = True
        mutated[path[0]][path[1]] = after
    elif name == "coherent_result_stationarity_claim":
        path = ("result", "stationarity_status")
        after = "stationary"
        mutated[path[0]][path[1]] = after
    elif name == "coherent_result_reference_qualification":
        path = ("result", "reference_qualification")
        after = "engineering-grade"
        mutated[path[0]][path[1]] = after
    elif name == "coherent_config_verification":
        path = ("configuration", "wall_model_verified")
        after = True
        mutated[path[0]][path[1]] = after
    elif name == "coherent_chunk_approval":
        path = ("benchmark_meta", "chunks", 0, "engineering_acceptance")
        after = "PASS"
        mutated[path[0]][path[1]][path[2]][path[3]] = after
    elif name == "coherent_chunk_verdict":
        path = ("benchmark_meta", "chunks", 0, "independent_verdict")
        after = "PASS"
        mutated[path[0]][path[1]][path[2]][path[3]] = after
    else:  # pragma: no cover - guarded by preregistration tests
        raise ValueError(f"unknown mutation: {name}")
    return mutated, path, after


def _get_path(value: Any, path: tuple[Any, ...]) -> Any:
    for key in path:
        value = value[key]
    return value


def _schema_errors(artifact: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    if set(artifact) != ARTIFACT_KEYS:
        missing = sorted(ARTIFACT_KEYS - set(artifact))
        extra = sorted(set(artifact) - ARTIFACT_KEYS)
        errors.append(f"{label} top-level keys differ: missing={missing}, extra={extra}")

    result = artifact.get("result")
    if not isinstance(result, dict):
        errors.append(f"{label}.result must be an object")
    elif set(result) != RESULT_KEYS:
        missing = sorted(RESULT_KEYS - set(result))
        extra = sorted(set(result) - RESULT_KEYS)
        errors.append(f"{label}.result keys differ: missing={missing}, extra={extra}")

    config = artifact.get("configuration")
    if not isinstance(config, dict):
        errors.append(f"{label}.configuration must be an object")
    elif set(config) != CONFIG_KEYS:
        missing = sorted(CONFIG_KEYS - set(config))
        extra = sorted(set(config) - CONFIG_KEYS)
        errors.append(f"{label}.configuration keys differ: missing={missing}, extra={extra}")

    meta = artifact.get("benchmark_meta")
    chunks = meta.get("chunks") if isinstance(meta, dict) else None
    if not isinstance(chunks, list):
        errors.append(f"{label}.benchmark_meta.chunks must be a list")
    else:
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                errors.append(f"{label}.benchmark_meta.chunks[{index}] must be an object")
            elif set(chunk) != CHUNK_KEYS:
                missing = sorted(CHUNK_KEYS - set(chunk))
                extra = sorted(set(chunk) - CHUNK_KEYS)
                errors.append(
                    f"{label}.benchmark_meta.chunks[{index}] keys differ: "
                    f"missing={missing}, extra={extra}"
                )
    return errors


def strict_validate_coherent_schema(
    previous: dict[str, Any],
    current: dict[str, Any],
    merged: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> list[str]:
    """X235 plus canonical key sets for previous, current, and merged artifacts."""

    errors = x235.strict_validate_merged_artifact(
        previous,
        current,
        merged,
        current_meta=current_meta,
        current_config=current_config,
    )
    if errors:
        return errors
    for label, artifact in (("previous", previous), ("current", current), ("merged", merged)):
        errors.extend(_schema_errors(_mapping(artifact, label), label))
    if current_config is not None and set(current_config) != CONFIG_KEYS:
        errors.append("current_config keys differ from canonical configuration schema")
    return list(dict.fromkeys(errors))


def _evaluate_mutation(
    previous: dict[str, Any], raw_current: dict[str, Any], name: str
) -> dict[str, Any]:
    current, path, after = _mutate_current(raw_current, name)
    merged = _safe_merge(previous, current)
    x235_errors = x235.strict_validate_merged_artifact(previous, current, merged)
    x252_errors = strict_validate_coherent_schema(previous, current, merged)
    return {
        "name": name,
        "changed_path": ".".join(str(part) for part in path),
        "after": after,
        "x235_errors": x235_errors,
        "x235_accepted": not x235_errors,
        "x252_errors": x252_errors,
        "x252_rejected": bool(x252_errors),
        "persisted_in_merged": _get_path(merged, path) == after,
    }


def _evaluate_control(
    previous: dict[str, Any], current: dict[str, Any], merged: dict[str, Any]
) -> dict[str, Any]:
    x235_errors = x235.strict_validate_merged_artifact(previous, current, merged)
    x252_errors = strict_validate_coherent_schema(previous, current, merged)
    return {
        "x235_errors": x235_errors,
        "x235_accepted": not x235_errors,
        "x252_errors": x252_errors,
        "x252_accepted": not x252_errors,
        "n_samples": len(merged["ct_time_series"]),
    }


def build_evidence(inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    verify_target_sources()
    prereg = _verify_prereg()
    if inputs is None:
        inputs = _load_inputs()
    previous = _mapping(inputs.get("previous"), "inputs.previous")
    raw_current = _mapping(inputs.get("raw_current"), "inputs.raw_current")

    mutations = [_evaluate_mutation(previous, raw_current, name) for name in MUTATION_NAMES]
    controls: list[dict[str, Any]] = []
    for name, control_previous, control_current, merged in _control_cases(inputs):
        row = {"name": name}
        row.update(_evaluate_control(control_previous, control_current, merged))
        controls.append(row)

    return {
        "schema": SCHEMA,
        "target": {
            "module": "tools.suboff_accuracy.x235_x231_output_binding_audit",
            "commit": TARGET_COMMIT,
            "source_sha256": dict(TARGET_SHA256),
            "all_hashes_ok": True,
        },
        "prereg_sha256": _sha256(PREREG),
        "inputs_sha256": _inputs_sha256(inputs),
        "inputs": copy.deepcopy(inputs),
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": {
            "mutation_total": len(mutations),
            "x235_false_accepts": sum(row["x235_accepted"] for row in mutations),
            "x235_persisted_output_mutations": sum(
                row["persisted_in_merged"] for row in mutations
            ),
            "x252_mutation_rejections": sum(row["x252_rejected"] for row in mutations),
            "legal_control_total": len(controls),
            "x235_legal_accepts": sum(row["x235_accepted"] for row in controls),
            "x252_legal_accepts": sum(row["x252_accepted"] for row in controls),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "limits": [
            "Static evidence-gate audit only; no flow-solver step or physical C_T accuracy claim.",
            "The four-sample resume artifact is sufficient to test schema binding, not physical stationarity.",
            "The production driver and X235 are not modified; integration remains a reviewable proposal.",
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
    fresh = build_evidence(inputs)
    return x235._strict_json_equal(saved, fresh, "evidence")


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X252 — X235 coherent current/merged schema-injection audit",
        "",
        "**Disposition: REQUEST_CHANGES；待独立复核。**",
        "",
        "## 1. 案例、契约与参考资格",
        "",
        "审计对象为 X235 `strict_validate_merged_artifact`。其合同是 claimed merge 必须与 fresh safe merge 一致；X252 检验该精确绑定在 current 与 merged 被协同修改时是否仍能执行 canonical schema。输入为 X235 归档的真实 4 样本同构续跑证据；本单不运行求解器，不声称复现物理 C_T，也不回答主锚偏差是否 <3%。涉及船舶安全的工程结论不替代专业审查与签审。",
        "",
        "## 2. 方法与执行路径",
        "",
        "1. 从 X235 归档输入独立重建 6 类合法控件。",
        "2. 对 current 施加预声明 8 类单概念 schema 注入，并由真实 X231 merge 生成协同 merged。",
        "3. 分别调用 X235 与 X252；X252 在 X235 之上强制 previous/current/merged 的顶层、result、configuration 与 chunk canonical 键集。",
        "4. 记录假接受、拒绝与持久化；一键 `--check` 从源码和输入重算并逐字段比较。",
        "",
        "预注册：`docs/suboff_accuracy/X252_prereg.json`；机器证据：`docs/suboff_accuracy/X252_x235_coherent_schema_audit.json`。",
        "",
        "## 3. 计算结果",
        "",
        f"- X235 协同变异假接受：**{summary['x235_false_accepts']}/{summary['mutation_total']}**。",
        f"- X235 持久化变异：**{summary['x235_persisted_output_mutations']}/{summary['mutation_total']}**。",
        f"- X252 拒绝：**{summary['x252_mutation_rejections']}/{summary['mutation_total']}**。",
        f"- 合法控件：X235 **{summary['x235_legal_accepts']}/{summary['legal_control_total']}**，X252 **{summary['x252_legal_accepts']}/{summary['legal_control_total']}**。",
        "- 求解器步、远端作业、GPU、节点小时均为 **0**。",
        "",
        "| 协同变异 | 注入路径 | X235 | X252 | 持久化 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in evidence["mutation_campaign"]:
        lines.append(
            f"| `{row['name']}` | `{row['changed_path']}` | "
            f"{'接受' if row['x235_accepted'] else '拒绝'} | "
            f"{'拒绝' if row['x252_rejected'] else '接受'} | "
            f"{'是' if row['persisted_in_merged'] else '否'} |"
        )
    lines.extend(
        [
            "",
            "| 合法控件 | 样本数 | X235 | X252 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in evidence["legal_controls"]:
        lines.append(
            f"| `{row['name']}` | {row['n_samples']} | "
            f"{'接受' if row['x235_accepted'] else '拒绝'} | "
            f"{'接受' if row['x252_accepted'] else '拒绝'} |"
        )
    lines.extend(
        [
            "",
            "## 4. 严重度排序与证据",
            "",
            "### F1 — HIGH：current 与 merged 协同注入可绕过完整输出绑定",
            "",
            "X235 的 expected 值由同一 current 生成，因此 current 中的额外键会进入 expected 与 merged；精确比较不能替代 canonical schema。8/8 预声明协同变异被 X235 接受并持久化，覆盖顶层审批、独立裁决、result 定常/参考资格、configuration 验证与 chunk 审批/裁决。",
            "",
            "### F2 — HIGH：未绑定声明可污染 SUBOFF 证据链",
            "",
            "这些字段不在求解器事实合同中，却可随续跑工件进入归档。若下游仅检查 X235 返回空错误，`PASS`、`stationary` 或 `engineering-grade` 会被误读为独立验证或参考资格。X252 以固定键集拒绝 8/8，同时保留 X235 的 benign `audit_note` 合法控件。",
            "",
            "## 5. 复现、测试与偏差",
            "",
            "```bash",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x252_x235_coherent_schema_audit.py --build docs/suboff_accuracy/X252_x235_coherent_schema_audit.json",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x252_x235_coherent_schema_audit.py --check",
            "PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x252_test_x235_coherent_schema_audit.py",
            "```",
            "",
            "测试证据见 `docs/suboff_accuracy/X252_verification.json`。本单没有物理参考值，C_T 偏差是否 <3% 为 **not_applicable**；证据门指标为 X235 假接受 8/8（目标 0/8），X252 为 0/8 假接受、0/6 合法误拒。",
            "",
            "## 6. 注意点、未运行项与处置",
            "",
            "- 未运行：生产 driver 集成、全仓测试、远端/GPU 求解、物理定常、网格收敛与主锚精度。",
            "- 未测试：并发文件替换、权限与资源耗尽；本单聚焦 JSON 工件 schema。",
            "- 独立性限制：实现与测试由同一执行者完成；未由异模型独立复核。",
            "- X235 的“完整输出绑定”在协同 current/merged 注入范围内被证伪；X252 只证明证据门缺陷与修复提案，不证明工程可用。",
            "",
            "**处置：REQUEST_CHANGES_TO_X235_CANONICAL_SCHEMA。** 建议在生产入口调用 X252 累积门，或将 canonical 键集检查移植进 X235；由独立验证单确认集成与回归。",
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
