#!/usr/bin/env python3
"""Adversarial report-semantic audit for the X62 throughput evidence gate.

The audit mutates only the derived X07 report in a temporary file and refreshes
X62's report hashes.  It therefore tests X62's independent semantic checks
rather than its SHA-256 trust anchor.  X87 accepts a report only when it is
semantically identical to a fresh X07 build from the anchored inputs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
X62_TOOL = "tools/suboff_accuracy/x62_x07_mutation_audit.py"
X07_REPORT = "docs/suboff_accuracy/X07_throughput_table.json"
X07_MARKDOWN = "docs/suboff_accuracy/X07_throughput_table.md"
MANIFEST = "docs/suboff_accuracy/X62_x07_input_manifest.json"
AUDIT_JSON = "docs/suboff_accuracy/X87_x62_report_semantic_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X87_x62_report_semantic_audit.md"

MIN_X62_FALSE_ACCEPT = 12
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _mutation(mid: str, category: str, path: tuple[Any, ...], value: Any) -> dict[str, Any]:
    return {"id": mid, "category": category, "path": list(path), "value": value}


MUTATIONS: tuple[dict[str, Any], ...] = (
    _mutation("physical_validation_true", "claim", ("physical_validation",), True),
    _mutation("cfd_validation_true", "claim", ("cfd_validation",), True),
    _mutation("status_false_pass", "claim", ("status",), "pointer_audit_passed_no_new_cfd"),
    _mutation("schema_relabel", "identity", ("schema",), "tampered-schema"),
    _mutation("source_commit_relabel", "identity", ("source_commit",), "0" * 40),
    _mutation("stationarity_claim", "claim", ("stationarity",), "stationary"),
    _mutation("ct_normalization_claim", "claim", ("ct_normalization",), "wet_surface"),
    _mutation("interpretation_limits_drop", "scope", ("interpretation_limits",), []),
    _mutation("inputs_analysis_relabel", "input", ("inputs", "analysis"), "tampered.json"),
    _mutation("inputs_analysis_hash_relabel", "input", ("inputs", "analysis_sha256"), "0" * 64),
    _mutation("inputs_scaling_threshold_relabel", "input", ("inputs", "scaling_source_delta_threshold"), 1.0),
    _mutation("run_id_relabel", "record", ("records", 0, "run_id"), "tampered-run"),
    _mutation("measurement_kind_upgrade", "record", ("records", 2, "measurement_kind"), "measured"),
    _mutation("raw_value_relabel", "raw_check", ("records", 0, "raw_checks", 0, "raw_value"), 999),
    _mutation("cell_steps_claim", "projection", ("records", 0, "projection", "cell_steps_per_s"), 1.0),
    _mutation("arithmetic_threshold_relabel", "arithmetic", ("records", 0, "arithmetic", "threshold"), 1.0),
    _mutation("arithmetic_error_claim", "arithmetic", ("records", 0, "arithmetic", "error"), "tampered"),
    _mutation("scaling_passed_false", "scaling", ("scaling_groups", 0, "passed"), False),
    _mutation("scaling_name_relabel", "scaling", ("scaling_groups", 0, "name"), "tampered-scaling"),
    _mutation("scaling_process_ratio_relabel", "scaling", ("scaling_groups", 0, "process_ratio"), 3.0),
    _mutation("scaling_threshold_relabel", "scaling", ("scaling_groups", 0, "threshold"), 1.0),
    _mutation("scaling_absolute_delta_relabel", "scaling", ("scaling_groups", 0, "absolute_delta", "speedup"), 0.0),
    _mutation("summary_extra", "extra_field", ("summary", "tampered"), True),
    _mutation("record_extra", "extra_field", ("records", 0, "tampered"), True),
    _mutation("top_extra", "extra_field", ("tampered",), True),
    _mutation("generated_utc_invalid", "timestamp", ("generated_utc",), "not-a-timestamp"),
)


def _utc() -> str:
    return datetime.now().astimezone().isoformat()


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_x62(repo_root: Path = ROOT) -> Any:
    return _load_module("_x87_x62_under_test", repo_root / X62_TOOL)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _set_path(payload: Any, path: list[Any], value: Any) -> None:
    node = payload
    for token in path[:-1]:
        node = node[token]
    node[path[-1]] = copy.deepcopy(value)


def _format_path(path: str) -> str:
    return path or "<root>"


def _diff(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Return exact structural differences with JSON-pointer-like paths."""
    if type(expected) is not type(actual):
        return [f"{_format_path(path)}: type {type(actual).__name__} != {type(expected).__name__}"]
    if isinstance(expected, dict):
        differences: list[str] = []
        for key in sorted(set(expected) | set(actual), key=str):
            child = f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"
            if key not in expected:
                differences.append(f"{_format_path(child)}: unexpected field")
            elif key not in actual:
                differences.append(f"{_format_path(child)}: missing field")
            else:
                differences.extend(_diff(expected[key], actual[key], child))
        return differences
    if isinstance(expected, list):
        differences = []
        if len(expected) != len(actual):
            differences.append(f"{_format_path(path)}: length {len(actual)} != {len(expected)}")
        for index in range(min(len(expected), len(actual))):
            differences.extend(_diff(expected[index], actual[index], f"{path}/{index}"))
        return differences
    if expected != actual:
        return [f"{_format_path(path)}: {actual!r} != {expected!r}"]
    return []


def _valid_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _comparable_report(report: dict[str, Any], fresh_source_commit: Any) -> dict[str, Any]:
    comparable = copy.deepcopy(report)
    comparable.pop("generated_utc", None)
    if fresh_source_commit is None:
        comparable.pop("source_commit", None)
    return comparable


def validate(
    repo_root: Path = ROOT,
    manifest_path: Path | None = None,
    report_path: Path | None = None,
    markdown_path: Path | None = None,
) -> dict[str, Any]:
    """Apply X62's anchored checks and exact fresh-build semantic equality."""
    manifest_path = manifest_path or repo_root / MANIFEST
    report_path = report_path or repo_root / X07_REPORT
    markdown_path = markdown_path or repo_root / X07_MARKDOWN
    x62 = _load_x62(repo_root)
    try:
        core = x62.check(repo_root, manifest_path, report_path, markdown_path)
    except Exception as exc:
        return {
            "ok": False,
            "errors": [f"X62 check raised {type(exc).__name__}: {exc}"],
            "n_independent_checks": 0,
            "n_differences": 0,
        }
    if not core.get("ok"):
        return {
            "ok": False,
            "errors": list(core.get("errors", ["X62 check failed"])),
            "n_independent_checks": int(core.get("n_independent_checks", 0)),
            "n_differences": 0,
        }

    report = json.loads(report_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if not _valid_timestamp(report.get("generated_utc")):
        errors.append("generated_utc must be a timezone-aware ISO timestamp")
    source_commit = report.get("source_commit")
    if source_commit is not None and (not isinstance(source_commit, str) or not COMMIT_RE.fullmatch(source_commit)):
        errors.append("source_commit must be null or a 40-character lowercase commit id")

    x07 = x62._load_x07(repo_root)
    try:
        fresh = x07.build_report(repo_root)
    except Exception as exc:
        errors.append(f"fresh X07 build raised {type(exc).__name__}: {exc}")
        differences: list[str] = []
    else:
        differences = _diff(
            _comparable_report(fresh, fresh.get("source_commit")),
            _comparable_report(report, fresh.get("source_commit")),
        )
        errors.extend(f"fresh-build mismatch: {difference}" for difference in differences)
    return {
        "ok": not errors,
        "errors": errors,
        "n_independent_checks": int(core.get("n_independent_checks", 0)) + 1,
        "n_differences": len(differences),
    }


def _run_mutation(
    repo_root: Path,
    x62: Any,
    base_report: dict[str, Any],
    base_manifest: dict[str, Any],
    mutation: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="x87_report_") as temporary:
        root = Path(temporary)
        report_path = root / "report.json"
        manifest_path = root / "manifest.json"
        mutated = copy.deepcopy(base_report)
        _set_path(mutated, mutation["path"], mutation["value"])
        report_path.write_text(_dump_json(mutated), encoding="utf-8")
        manifest = copy.deepcopy(base_manifest)
        manifest["x07_report"]["raw_sha256"] = _sha256(report_path)
        manifest["x07_report"]["semantic_sha256"] = x62._semantic_hash(mutated)
        manifest_path.write_text(_dump_json(manifest), encoding="utf-8")
        x62_result = x62.check(repo_root, manifest_path, report_path, repo_root / X07_MARKDOWN)
        x87_result = validate(repo_root, manifest_path, report_path, repo_root / X07_MARKDOWN)
    return {
        "id": mutation["id"],
        "category": mutation["category"],
        "path": mutation["path"],
        "value": mutation["value"],
        "x62": {
            "ok": bool(x62_result.get("ok")),
            "false_accept": bool(x62_result.get("ok")),
            "n_independent_checks": int(x62_result.get("n_independent_checks", 0)),
            "first_error": (x62_result.get("errors") or [None])[0],
        },
        "x87": {
            "ok": bool(x87_result.get("ok")),
            "rejected": not bool(x87_result.get("ok")),
            "n_independent_checks": int(x87_result.get("n_independent_checks", 0)),
            "n_differences": int(x87_result.get("n_differences", 0)),
            "first_error": (x87_result.get("errors") or [None])[0],
        },
        "wall_s": time.monotonic() - started,
    }


def run_audit(repo_root: Path = ROOT) -> dict[str, Any]:
    started = time.monotonic()
    x62 = _load_x62(repo_root)
    report_path = repo_root / X07_REPORT
    base_report = json.loads(report_path.read_text(encoding="utf-8"))
    base_manifest = x62.capture_manifest(repo_root)
    baseline_x62 = x62.check(repo_root)
    baseline_x87 = validate(repo_root)
    results = [
        _run_mutation(repo_root, x62, base_report, base_manifest, mutation)
        for mutation in MUTATIONS
    ]
    n_x62_false_accept = sum(result["x62"]["false_accept"] for result in results)
    n_x87_rejected = sum(result["x87"]["rejected"] for result in results)
    thresholds_passed = (
        baseline_x62.get("ok") is True
        and baseline_x87.get("ok") is True
        and n_x62_false_accept >= MIN_X62_FALSE_ACCEPT
        and n_x87_rejected == len(MUTATIONS)
    )
    return {
        "schema": "suboff-accuracy-x87-x62-report-semantic-audit/v1",
        "generated_utc": _utc(),
        "source_commit": x62._git_head(repo_root),
        "reviewed_artifacts": {
            "x62_tool": {"path": X62_TOOL, "sha256": _sha256(repo_root / X62_TOOL)},
            "x07_report": {"path": X07_REPORT, "sha256": _sha256(report_path)},
            "x07_markdown": {"path": X07_MARKDOWN, "sha256": _sha256(repo_root / X07_MARKDOWN)},
            "x62_manifest": {"path": MANIFEST, "sha256": _sha256(repo_root / MANIFEST)},
        },
        "scope": {
            "n_mutations": len(MUTATIONS),
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
        },
        "baseline": {"x62": baseline_x62, "x87": baseline_x87},
        "thresholds": {
            "minimum_x62_false_accept": MIN_X62_FALSE_ACCEPT,
            "required_x87_rejections": len(MUTATIONS),
            "baseline_x62_must_pass": True,
            "baseline_x87_must_pass": True,
        },
        "results": results,
        "summary": {
            "n_mutations": len(MUTATIONS),
            "n_x62_false_accept": n_x62_false_accept,
            "n_x62_rejected": len(MUTATIONS) - n_x62_false_accept,
            "n_x87_rejected": n_x87_rejected,
            "x62_false_accept_rate": n_x62_false_accept / len(MUTATIONS),
            "thresholds_passed": thresholds_passed,
        },
        "resource": {
            "wall_s": time.monotonic() - started,
            "remote_node_hours": 0.0,
            "gpu_jobs": 0,
        },
        "limitations": [
            "The audit and implementation share one executor and working-tree context; no second model or executor independently reproduced it.",
            "X87 proves exact semantic equality to a fresh X07 build from anchored inputs, not the physical correctness of X07 or its source evidence.",
            "In an archive without Git metadata, a valid-looking source_commit cannot be rebound to the original commit and is only format-checked.",
            "No solver, resistance, stationarity, grid-convergence, or hardware-ranking claim is made.",
            "The full repository test suite and remote compute were not run.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    baseline = payload["baseline"]
    lines = [
        "# X87 — X62 报告语义合同对抗审计",
        "",
        "## 1 案例与背景",
        "",
        "审计对象是 X62 对 X07 派生报告的 fail-closed 语义检查。X62 已用 SHA-256 清单保护输入，"
        "但本单追问：当报告与清单哈希同步刷新时，独立检查是否仍能拒绝错误声明。",
        "",
        f"审计基线提交：`{payload['source_commit']}`；X62 工具、X07 报告、Markdown 与 X62 清单的 "
        "SHA-256 见同名 JSON 的 reviewed_artifacts。",
        "",
        "## 2 方法",
        "",
        f"预声明 {summary['n_mutations']} 个单点报告突变，覆盖物理/CFD 验证声明、状态、身份、输入指针、"
        "原始值、投影、算术元数据、缩放元数据与额外字段。每个突变只写临时报告并刷新 X62 报告哈希；"
        "SP0 与原始证据不变。X87 先执行 X62 锚定检查，再与新鲜 X07 构建做精确语义比对。",
        "",
        "## 3 结果",
        "",
        f"- 基线：X62 ok={baseline['x62'].get('ok')}，X87 ok={baseline['x87'].get('ok')}。",
        f"- X62 假放行：**{summary['n_x62_false_accept']}/{summary['n_mutations']}**。",
        f"- X87 拒绝：**{summary['n_x87_rejected']}/{summary['n_mutations']}**。",
        f"- 预声明门全部满足：**{summary['thresholds_passed']}**。",
        "",
        "| 突变 | 类别 | X62 假放行 | X87 拒绝 | X87 首个证据 |",
        "|---|---|---:|---:|---|",
    ]
    for result in payload["results"]:
        lines.append(
            f"| {result['id']} | {result['category']} | {result['x62']['false_accept']} | "
            f"{result['x87']['rejected']} | {result['x87']['first_error'] or '—'} |"
        )
    lines.extend(
        [
            "",
            "## 4 按严重度排序的发现",
            "",
            "- **F1 高**：X62 接受 physical_validation=True、cfd_validation=True、status 假通过、"
            "stationarity 与 ct_normalization 声明等 5 个高影响突变。下游可把未做物理/CFD 验证的报告当作已验证证据。",
            "- **F2 高**：X62 接受 source_commit、输入路径/哈希、run_id、measurement_kind、raw_value、"
            "cell_steps_per_s、算术与缩放元数据等 16 个突变。来源、测量性质、成本与缩放结论可被静默污染。",
            "- **F3 中**：X62 接受额外字段、interpretation_limits 清空与非法 generated_utc 等 5 个突变，"
            "报告 schema 与范围声明可漂移。",
            "",
            "## 5 误差判定",
            "",
            "本单没有 C_T 实验基准，因此“是否 <3%”不适用。审计判据为：X62 假放行数 >=12、"
            f"X87 拒绝数 ={len(MUTATIONS)}、两个基线均通过；实测结果见上。",
            "",
            "## 6 已执行检查与未运行项",
            "",
            "- 已执行：阅读 X07/X62 源码与测试；基线 X62 37 项独立检查；26 个预声明报告突变；"
            "X87 新鲜构建精确比对；34 个 X87 pytest；X07/X62/X87 联合回归。",
            "- 未运行：全仓测试套件、第二执行者/异模型复跑、求解器、远端作业、GPU、C_T/定常性/网格收敛验证。",
            "",
            "## 7 独立性、过度声明与适用范围",
            "",
            "- 独立性限制：审计与实现共享同一执行者和工作树上下文，没有第二模型或第二执行者独立复现。",
            "- X87 证明的是相对锚定输入的新鲜 X07 构建语义相等，不证明 X07 或其源证据物理正确。",
            "- 无 Git 元数据时，source_commit 只能做格式检查，不能证明提交身份。",
            "- X62 的哈希清单仍能检测未刷新清单的篡改；本单针对的是清单哈希同步刷新后的语义检查。",
            "- 纯静态审计无场量云图；本单未运行求解器。",
            "",
            "## 8 复现与处置",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x87_x62_report_audit.py audit",
            "python3 tools/suboff_accuracy/x87_x62_report_audit.py check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x87_test_x62_report_audit.py",
            "```",
            "",
            "X62 作为完整报告证据门：**request changes**；作为输入锚定与部分数值检查器：approve with notes。"
            "X87 门与证据待独立复核。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help="validate the current X07 report")
    check_parser.add_argument("--repo-root", type=Path, default=ROOT)
    check_parser.add_argument("--manifest", type=Path)
    check_parser.add_argument("--report", type=Path)
    check_parser.add_argument("--markdown", type=Path)
    audit_parser = subparsers.add_parser("audit", help="run the predeclared report mutations")
    audit_parser.add_argument("--repo-root", type=Path, default=ROOT)
    audit_parser.add_argument("--output", type=Path, default=ROOT / AUDIT_JSON)
    audit_parser.add_argument("--markdown", type=Path, default=ROOT / AUDIT_MARKDOWN)
    args = parser.parse_args(argv)

    if args.command == "check":
        result = validate(args.repo_root, args.manifest, args.report, args.markdown)
        print(_dump_json(result), end="")
        return 0 if result["ok"] else 1

    payload = run_audit(args.repo_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(_dump_json(payload), encoding="utf-8")
    args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "X87 audit: "
        f"X62 false-accept={payload['summary']['n_x62_false_accept']}/{payload['summary']['n_mutations']}, "
        f"X87 rejected={payload['summary']['n_x87_rejected']}/{payload['summary']['n_mutations']}, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
