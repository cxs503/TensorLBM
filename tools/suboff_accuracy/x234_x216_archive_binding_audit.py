#!/usr/bin/env python3
"""X234: residual audit of X216 archive identity and hash binding.

The audit constructs semantically valid but non-canonical archive variants and
checks whether X216's strict archive validator binds them to the four frozen
source archives.  It performs no flow-solver steps.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tools.suboff_accuracy import x208_archive_stationarity_audit as x208
from tools.suboff_accuracy import x216_x208_residual_audit as target

SCHEMA = "suboff-accuracy/x234/x216-archive-binding-audit/v1"
TARGET_COMMIT = "08d9f8e0ecbb56e9b49fb50751166324e7cf98bd"
TARGET_SOURCE = Path("tools/suboff_accuracy/x216_x208_residual_audit.py")
TARGET_JSON = Path("docs/suboff_accuracy/X216_x208_residual_audit.json")
TARGET_MD = Path("docs/suboff_accuracy/X216_x208_residual_audit.md")
TARGET_TEST = Path("tools/suboff_accuracy/x216_test_x208_residual_audit.py")
X208_SOURCE = Path("tools/suboff_accuracy/x208_archive_stationarity_audit.py")
PREREG = Path("docs/suboff_accuracy/X234_prereg.json")
REPORT_MD = Path("docs/suboff_accuracy/X234_x216_archive_binding_audit.md")
TARGET_HASHES = {
    str(TARGET_SOURCE): "5b7a6f163e1f70b059e7b5b80d2adecc28cd78689503fb46d598ed8b5c64cd5e",
    str(TARGET_JSON): "5acfaaabf5862ce98858e893e45326bc9feb976b3b7453d9f1838e08919a5cca",
    str(TARGET_MD): "c3a98d66e411e8061647efd31e8849520b423b3080d86bb1bb558b1f47823502",
    str(TARGET_TEST): "842b1737613253ac70ffb78a4d910bfb98616f86b6baf03dacd261744376dfa9",
    str(X208_SOURCE): "86f3b9db8d8c41fdb92d6d4dc980bb68f68925469e2219eca3ca2bff52cd5a2f",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _frozen_archives() -> dict[str, tuple[str, str]]:
    """Return digest -> (repository path, run id) for the four frozen archives."""

    frozen: dict[str, tuple[str, str]] = {}
    for relative in x208.ARCHIVE_PATHS:
        key = str(relative)
        digest = x208.EXPECTED_HASHES[key]
        blob = json.loads((ROOT / relative).read_text(encoding="utf-8"))
        run_id = blob["benchmark_meta"]["run_id"]
        frozen[digest] = (key, run_id)
    _require(len(frozen) == 4, "expected four distinct frozen archive hashes")
    return frozen


def strict_validate_archive(path: Path) -> list[str]:
    """Validate an archive against frozen bytes, strict JSON, and X208 semantics."""

    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [f"archive read failed: {type(exc).__name__}"]
    digest = _sha256_bytes(raw)
    frozen = _frozen_archives()
    expected = frozen.get(digest)
    if expected is None:
        return [f"archive sha256 is not one of the four frozen sources: {digest}"]
    try:
        target.strict_json_loads(raw.decode("utf-8"))
    except (ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return [f"strict JSON load failed: {exc}"]
    try:
        archive = x208._load_archive(path, expected_sha256=digest)
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        return [f"archive semantic check failed: {type(exc).__name__}: {exc}"]
    if archive["run_id"] != expected[1]:
        return [f"archive run_id does not match frozen identity: {archive['run_id']}"]
    return []


def _canonical_blob() -> dict[str, Any]:
    path = ROOT / x208.ARCHIVE_PATHS[0]
    return json.loads(path.read_text(encoding="utf-8"))


def _mutate_blob(name: str) -> dict[str, Any]:
    blob = copy.deepcopy(_canonical_blob())
    meta = blob["benchmark_meta"]
    config = blob["configuration"]
    series = blob["ct_time_series"]
    if name == "run_id_alias":
        meta["run_id"] = "S0-A1-G0-copy"
    elif name == "total_steps_decrement":
        meta["steps"] = int(meta["steps"]) - 1
        series.pop()
    elif name == "warmup_window_alias":
        meta["window_start_steps"] = int(meta["window_start_steps"]) + 1
    elif name == "grid_shape_alias":
        meta["grid_shape"] = [int(meta["grid_shape"][0]) + 1, *meta["grid_shape"][1:]]
    elif name == "lattice_speed_alias":
        config["lattice_speed"] = float(config["lattice_speed"]) + 0.01
    elif name == "ct_sample_alias":
        series[0]["ct_cv"] = float(series[0]["ct_cv"]) + 0.001
    elif name == "extra_benchmark_meta_key":
        meta["x234_audit_note"] = "non-canonical metadata"
    elif name == "extra_configuration_key":
        config["x234_audit_note"] = "non-canonical configuration"
    elif name == "extra_history_row_key":
        series[0]["x234_audit_note"] = "non-canonical history row"
    elif name == "result_ct_alias":
        blob["result"]["Ct_cv"] = float(blob["result"]["Ct_cv"]) + 0.001
    elif name == "schema_alias":
        blob["schema"] = "tensorlbm.suboff-wallmodel-les/v1-copy"
    elif name == "y_plus_history_alias":
        blob["y_plus_history"]["max"].append(1.0)
    else:
        raise ValueError(f"unknown archive mutation: {name}")
    return blob


MUTATION_NAMES = (
    "run_id_alias",
    "total_steps_decrement",
    "warmup_window_alias",
    "grid_shape_alias",
    "lattice_speed_alias",
    "ct_sample_alias",
    "extra_benchmark_meta_key",
    "extra_configuration_key",
    "extra_history_row_key",
    "result_ct_alias",
    "schema_alias",
    "y_plus_history_alias",
)

CATEGORIES = {
    "run_id_alias": "identity",
    "total_steps_decrement": "run_metadata",
    "warmup_window_alias": "run_metadata",
    "grid_shape_alias": "physics_metadata",
    "lattice_speed_alias": "physics_metadata",
    "ct_sample_alias": "force_history",
    "extra_benchmark_meta_key": "unbound_metadata",
    "extra_configuration_key": "unbound_metadata",
    "extra_history_row_key": "unbound_metadata",
    "result_ct_alias": "derived_result",
    "schema_alias": "document_identity",
    "y_plus_history_alias": "auxiliary_history",
}


def _write_mutation(path: Path, name: str) -> str:
    blob = _mutate_blob(name)
    raw = (json.dumps(blob, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _target_outcome(path: Path) -> dict[str, Any]:
    try:
        errors = target.strict_validate_archive(path)
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError) as exc:
        return {"outcome": "crash", "error": f"{type(exc).__name__}: {exc}"}
    return {"outcome": "false_accept" if not errors else "rejected", "errors": errors}


def _semantic_loader_outcome(path: Path) -> dict[str, Any]:
    try:
        loaded = x208._load_archive(path)
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError) as exc:
        return {"accepted": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"accepted": True, "run_id": loaded["run_id"], "samples": len(loaded["values"])}


def build_report() -> dict[str, Any]:
    for relative, expected in TARGET_HASHES.items():
        _require(_sha256(ROOT / relative) == expected, f"frozen target hash mismatch: {relative}")
    _require(_sha256(ROOT / PREREG) == _prereg_hash(), "prereg hash mismatch")

    canonical_rows: list[dict[str, Any]] = []
    for relative in x208.ARCHIVE_PATHS:
        path = ROOT / relative
        target_errors = target.strict_validate_archive(path)
        strict_errors = strict_validate_archive(path)
        _require(not target_errors, f"X216 rejected canonical archive: {relative}")
        _require(not strict_errors, f"X234 rejected canonical archive: {relative}")
        canonical_rows.append(
            {
                "path": str(relative),
                "run_id": json.loads(path.read_text(encoding="utf-8"))["benchmark_meta"]["run_id"],
                "sha256": _sha256(path),
                "x216_accepted": True,
                "x234_accepted": True,
            }
        )

    mutation_rows: list[dict[str, Any]] = []
    canonical_digest = _sha256(ROOT / x208.ARCHIVE_PATHS[0])
    with tempfile.TemporaryDirectory(prefix="x234_") as temporary:
        directory = Path(temporary)
        for name in MUTATION_NAMES:
            path = directory / f"{name}.json"
            mutated_digest = _write_mutation(path, name)
            semantic = _semantic_loader_outcome(path)
            _require(semantic["accepted"], f"mutation is not semantically valid: {name}: {semantic}")
            target_result = _target_outcome(path)
            _require(target_result["outcome"] == "false_accept", f"X216 outcome not reproduced: {name}: {target_result}")
            strict_errors = strict_validate_archive(path)
            _require(bool(strict_errors), f"X234 accepted mutation: {name}")
            mutation_rows.append(
                {
                    "mutation": name,
                    "category": CATEGORIES[name],
                    "canonical_sha256": canonical_digest,
                    "mutated_sha256": mutated_digest,
                    "x208_semantic_loader": semantic,
                    "target_x216": target_result,
                    "strict_x234_rejected": True,
                    "strict_errors": strict_errors,
                }
            )

    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "source_path": str(TARGET_SOURCE),
            "source_sha256": TARGET_HASHES[str(TARGET_SOURCE)],
            "json_path": str(TARGET_JSON),
            "json_sha256": TARGET_HASHES[str(TARGET_JSON)],
            "markdown_path": str(TARGET_MD),
            "markdown_sha256": TARGET_HASHES[str(TARGET_MD)],
            "test_path": str(TARGET_TEST),
            "test_sha256": TARGET_HASHES[str(TARGET_TEST)],
            "dependency_path": str(X208_SOURCE),
            "dependency_sha256": TARGET_HASHES[str(X208_SOURCE)],
        },
        "prereg": {"path": str(PREREG), "sha256": _prereg_hash()},
        "scope": {
            "predeclared_mutations": len(MUTATION_NAMES),
            "canonical_archives": len(canonical_rows),
            "solver_steps": 0,
            "remote_jobs": 0,
        },
        "summary": {
            "x216_false_accepts": len(mutation_rows),
            "x208_semantic_loader_accepts": len(mutation_rows),
            "x234_mutations_rejected": len(mutation_rows),
            "canonical_archives_accepted": len(canonical_rows),
            "all_predictions_reproduced": True,
        },
        "canonical_archives": canonical_rows,
        "mutations": mutation_rows,
        "findings": [
            {
                "id": "X234-F1",
                "severity": "high",
                "title": "X216 strict archive validation is not bound to frozen archive identity",
                "evidence": {
                    "false_accepts": len(mutation_rows),
                    "mutations": list(MUTATION_NAMES),
                    "affected_scope": "any semantically valid JSON archive passed to strict_validate_archive",
                },
            },
            {
                "id": "X234-F2",
                "severity": "high",
                "title": "Run identity, physics metadata, force samples, and derived results can all change without rejection",
                "evidence": {
                    "categories": sorted(set(CATEGORIES.values())),
                    "canonical_archives": len(canonical_rows),
                },
            },
            {
                "id": "X234-F3",
                "severity": "medium",
                "title": "X216 canonical bundle checks do not protect direct strict_validate_archive callers",
                "evidence": {
                    "direct_call_false_accepts": len(mutation_rows),
                    "note": "the public archive validator checks syntax and semantics but not membership in the frozen set",
                },
            },
        ],
        "disposition": "REQUEST_CHANGES",
        "limitations": [
            "Static evidence-gate audit only; no flow-solver step or physical C_T accuracy claim.",
            "Mutated archives are constructed serialization controls, not solver runs.",
            "The four canonical archives remain the only accepted byte sequences.",
            "Future stationarity after extension is not predicted.",
            "Independent different-model review remains required.",
        ],
    }


def _prereg_hash() -> str:
    return "266e2a56f8f0500308aa9b7d89b39b24f6226182537bc69001314666cb3d87a2"


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# X234 — X216 归档身份与哈希绑定残余审计",
        "",
        "**Disposition: REQUEST_CHANGES；待异模型独立复核。**",
        "",
        "## 1. 案例、契约与参考资格",
        "",
        f"审计对象是 X216（提交 `{report['target']['commit']}`）的 `strict_validate_archive`。X216 将自身定位为 X208 归档定常严格门的累积修复；本单检验其直接归档验证入口是否把输入绑定到四份冻结力史。",
        "",
        "冻结参考仍为仓内四份 SUBOFF 裸艇归档及其 SHA-256；本单不重新计算物理阻力，因此不能回答主锚 C_T 偏差是否 <3%。涉及船舶安全的工程结论不替代专业审查与签审。",
        "",
        "## 2. 方法与执行路径",
        "",
        "1. 绑定 X216 源码、JSON、Markdown、测试及其 X208 依赖的 SHA-256。",
        "2. 从 canonical `S0-A1-G0` 构造 12 个单概念变异，覆盖身份、步数、热身、网格、速度、力史、额外元数据、派生结果和辅助历史。",
        "3. 先证明每个变异都能通过 X208 `_load_archive` 的语义合同，再调用 X216 `strict_validate_archive`。",
        "4. X234 先计算归档字节 SHA-256，并要求其属于四份冻结归档；随后执行严格 JSON 解析、X208 语义检查和 run_id 身份检查。",
        "",
        "复现命令：",
        "",
        "```bash",
        "PYTHONPATH=$PWD:$PWD/src python3 tools/suboff_accuracy/x234_x216_archive_binding_audit.py --check",
        "PYTHONPATH=$PWD:$PWD/src pytest -q tools/suboff_accuracy/x234_test_x216_archive_binding_audit.py",
        "```",
        "",
        "## 3. 计算结果",
        "",
        "| 指标 | 结果 |",
        "|---|---:|",
        f"| X216 假接受 | {summary['x216_false_accepts']}/{report['scope']['predeclared_mutations']} |",
        f"| X208 语义加载器接受 | {summary['x208_semantic_loader_accepts']}/{report['scope']['predeclared_mutations']} |",
        f"| X234 严格门拒绝 | {summary['x234_mutations_rejected']}/{report['scope']['predeclared_mutations']} |",
        f"| canonical 归档接受 | {summary['canonical_archives_accepted']}/{report['scope']['canonical_archives']} |",
        f"| 求解器步数 | {report['scope']['solver_steps']} |",
        f"| 远端作业数 | {report['scope']['remote_jobs']} |",
        "",
        "| 变异 | 类别 | X216 | X234 |",
        "|---|---|---|---|",
    ]
    for row in report["mutations"]:
        lines.append(f"| `{row['mutation']}` | {row['category']} | {row['target_x216']['outcome']} | rejected |")
    lines.extend(
        [
            "",
            "## 4. 严重度排序的发现",
            "",
        ]
    )
    for finding in report["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity'].upper()}：{finding['title']}")
        lines.append("")
        lines.append(f"证据：`{json.dumps(finding['evidence'], ensure_ascii=False, sort_keys=True)}`")
        lines.append("")
    lines.extend(
        [
            "## 5. 测试证据与未执行项",
            "",
            "- `--check` 同时比对机器证据与由报告程序化渲染的 Markdown，避免数字手抄。",
            "- 测试覆盖 12/12 变异、4/4 canonical、语义加载器接受、身份/哈希绑定、重复键与文档篡改拒绝。",
            "- 未运行求解器，未生成本地或远端物理力史；未预测延长后的未来漂移、趋势或 CI95；未做实验 C_T 对比、网格收敛或工程验收。",
            "- 本单与 X216 由同一执行者完成，异模型独立复核尚未进行；不得把本审计视为工程验收。",
            "",
            "## 6. 过度声明与处置",
            "",
            "X216 对 X208 的既有类型、序列化和 Markdown 绑定修复没有被本单证伪；被证伪的是其直接归档验证入口对“合法但非冻结归档”的拒绝保证。据此对 X216 作出 **REQUEST_CHANGES**。",
            "",
            "建议修复：在 `strict_validate_archive` 入口先要求归档 SHA-256 属于四份冻结源，再执行严格解析和语义检查；不得只依赖调用方后续传入 canonical bundle。",
            "",
            "## 7. 证据与图件说明",
            "",
            "机器证据：`docs/suboff_accuracy/X234_x216_archive_binding_audit.json`；盲预测：`docs/suboff_accuracy/X234_prereg.json`。本单只有静态证据门分析，没有速度/压力场，因此仓内不附场量云图；API 进展报告另附变异结果比较图。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/suboff_accuracy/X234_x216_archive_binding_audit.json")
    parser.add_argument("--markdown-out", type=Path, default=ROOT / REPORT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_report()
        markdown = render_markdown(report)
        if args.check:
            _require(args.out.exists(), f"missing evidence file: {args.out}")
            _require(args.markdown_out.exists(), f"missing Markdown file: {args.markdown_out}")
            committed = target.strict_json_loads(args.out.read_text(encoding="utf-8"))
            _require(target._strict_equal(committed, report, "$"), "committed evidence differs")
            _require(args.markdown_out.read_text(encoding="utf-8") == markdown, "committed Markdown differs")
        else:
            args.out.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            args.markdown_out.write_text(markdown, encoding="utf-8")
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError) as exc:
        print(f"X234 audit failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        f"X234: x216_false_accept={report['summary']['x216_false_accepts']}/12, "
        f"x234_reject={report['summary']['x234_mutations_rejected']}/12, "
        f"canonical_accept={report['summary']['canonical_archives_accepted']}/4"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
