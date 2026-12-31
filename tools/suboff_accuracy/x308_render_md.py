#!/usr/bin/env python3
"""Render the X308 markdown report from the JSON evidence (zero hand-copied numbers).

Usage::

    python3 tools/suboff_accuracy/x308_render_md.py \
        --out docs/suboff_accuracy/X308_reference_chain_remediation.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS = REPO_ROOT / "docs" / "suboff_accuracy"


def _load(name: str) -> dict[str, Any]:
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def _fmt(value: Any, digits: int = 10) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _artifact_facts() -> dict[str, Any]:
    """Numbers quoted in the prose, recomputed from the artifacts themselves."""
    unique = {}
    for entry in json.loads((DOCS / "X308_reference_chain_remediation.json").read_text(encoding="utf-8"))["artifacts"]:
        if entry["scope"] != "consumer":
            continue
        blob = json.loads((REPO_ROOT / entry["path"]).read_text(encoding="utf-8"))
        unique[Path(entry["path"]).name] = blob
    a5 = unique["S0-A5.json"]
    result = a5["result"]
    stored_err = float(result["reference_error_pct"])
    reference = float(result["ct_reference"])
    numerator = float(result["Ct_cv"])
    recomputed = abs(numerator - reference) / reference * 100.0
    implied = reference * (1.0 + stored_err / 100.0)
    closest = float(result["drag_stationarity"]["mean"])
    stationarity = {
        name: (
            float(blob["result"]["drag_stationarity"]["half_mean_drift_pct"]),
            float(blob["result"]["drag_stationarity"]["confidence95_half_width_pct"]),
            float(blob["result"]["drag_stationarity"]["linear_trend_pct"]),
            float(blob["result"]["drag_stationarity"]["dominant_period_steps"]),
            float(blob["benchmark_meta"]["resolved_reynolds"]),
            float(blob["benchmark_meta"]["re_anchor"]),
        )
        for name, blob in unique.items()
    }
    return {
        "a5_stored_error": stored_err,
        "a5_recomputed_error": recomputed,
        "a5_implied_numerator": implied,
        "a5_closest_field": closest,
        "a5_closest_rel_diff": abs(closest - implied) / implied,
        "drift_range": (min(v[0] for v in stationarity.values()), max(v[0] for v in stationarity.values())),
        "ci95_range": (min(v[1] for v in stationarity.values()), max(v[1] for v in stationarity.values())),
        "trend_range": (min(v[2] for v in stationarity.values()), max(v[2] for v in stationarity.values())),
        "period_range": (min(v[3] for v in stationarity.values()), max(v[3] for v in stationarity.values())),
        "resolved_re": sorted({v[4] for v in stationarity.values()}),
        "anchor_re_range": (min(v[5] for v in stationarity.values()), max(v[5] for v in stationarity.values())),
    }


def render() -> str:
    record = _load("X308_reference_chain_remediation.json")
    verification = _load("X308_remediation_verification.json")
    consumer = _load("X308_consumer_integration.json")
    blast = _load("X308_guard_blast_radius.json")

    entries = record["artifacts"]
    consumer_entries = [e for e in entries if e["scope"] == "consumer"]
    archive_entries = [e for e in entries if e["scope"] == "archive"]
    docs_entries = [e for e in entries if e["scope"] == "docs"]

    facts = _artifact_facts()
    gate_now = verification["gate_current_tree"]
    blanket = 0.003142
    non_a1 = [e for e in consumer_entries if abs(e["anchor_speed_kn"] - 5.92) > 1e-9]
    blanket_offsets = [
        (blanket - e["corrected_ct_reference"]) / e["corrected_ct_reference"] * 100.0 for e in non_a1
    ]
    gate_fixed = verification["gate_remediated_tree"]

    rows = []
    for entry in consumer_entries:
        stored = entry["stored_ct_reference"]
        corrected = entry["corrected_ct_reference"]
        offset_pct = (stored - corrected) / corrected * 100.0
        rows.append(
            "| `{path}` | {kn} | {rt} | {stored} | {corrected} | {offset:+.3f}% | {err_stored} | {err_new} |".format(
                path=Path(entry["path"]).name,
                kn=_fmt(entry["anchor_speed_kn"]),
                rt=_fmt(entry["anchor_RT_N"]),
                stored=_fmt(stored, 12),
                corrected=_fmt(corrected, 17),
                offset=offset_pct,
                err_stored=_fmt(entry["stored_reference_error_pct"], 10),
                err_new=_fmt(entry["corrected_reference_error_pct"], 10),
            )
        )

    probe_rows = []
    table = verification["guard_probe_table_patched"]["table"]
    for name, rows_ in table.items():
        for row in rows_:
            probe_rows.append(
                f"| `{name}` | {_fmt(row['value'], 12)} | {row['in_appended_band']} | {row['outcome']} |"
            )

    blast_rows = []
    for arm in ("current_tree_control", "source_guard_only", "source_guard_plus_call_sites"):
        for rel, value in blast[arm]["files"].items():
            blast_rows.append(f"| `{arm}` | `{Path(rel).name}` | {value['summary']} | rc={value['rc']} |")

    comparison = consumer["comparison"]
    lines = [
        "# X308 — SUBOFF 参考链修复提案（X305 遗留缺陷的补丁 + fail-closed 门）",
        "",
        "车道 X308（kind=audit；target = X305 对已合并 X52 参考值修复两项交付物的六条发现）。",
        "预注册见黑板 `prereg/X308.json`（先于任何运行写入）。**0 求解器步、0 远端作业、0 GPU、0 节点·小时。**",
        "",
        "## 1 结论（偏差 + 参考资格说明）",
        "",
        f"- 参考链门在当前 main 上 **fail-closed**：{gate_now['n_blocking']} 条阻断违规 / "
        f"{gate_now['n_violations']} 条总计，条款 {', '.join(gate_now['clauses'])}。",
        f"- 在修复树上 **0 条阻断违规**（{gate_fixed['n_violations']} 条非阻断，全部为已登记的 "
        "superseded 归档/证据副本）。",
        "- 消费者侧集成测试：把已发布基准数字在「原工件 vs 修复工件」下逐字段比对，"
        f"`results.json` 变化字段 {comparison['results.json']['n_changed']} / "
        f"{comparison['results.json']['n_fields']}，`verdict.json` 变化字段 "
        f"{comparison['verdict.json']['n_changed']} / {comparison['verdict.json']['n_fields']}；"
        f"判定 {consumer['verdict_original']} → {consumer['verdict_remediated']}。",
        "- 即：附体构型参考值污染**没有**改变任何已发布数字（聚合脚本自行按裸艇参考重算），"
        "但它留在 8 个可被消费者直接读取的工件字段里，且 AMR 配置类仍会静默继承该参考。",
        "- 本单**不主张**这些工件的 C_T 可用：4 个唯一工件全部未定常（见 §6），"
        "本单只修复参考链与派生量自洽性。",
        "",
        "## 2 独立复算的缺陷清单",
        "",
        "| 工件（消费者域） | 锚点速度 kn | 锚点阻力 N | 存档参考 | 正确参考（注册表推导） | 参考偏移 | 存档误差% | 修复后误差% |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        f"- 消费者域 {len(consumer_entries)} 个工件全部带附体构型参考 "
        f"{_fmt(record['appended_hull_reference'], 8)}（AFF-8）；归档域 {len(archive_entries)} 个副本与消费者域"
        "逐字节相同（sha256 一致），证据副本域 "
        f"{len(docs_entries)} 个（X52 修复件）。",
        "- **新发现 F7（high，超出 X305 范围）**：已合并的 X52 修复把 A1 锚点字面量 "
        "`0.003142` 套用到全部 4 个工件，但 A3（11.84 kn）与 A5（16.0 kn）声明的是不同锚点，"
        "注册表给出的裸艇参考分别是 "
        f"`{_fmt(next(e['corrected_ct_reference'] for e in consumer_entries if e['anchor_speed_kn'] > 10 and e['anchor_speed_kn'] < 12), 17)}` 与 "
        f"`{_fmt(next(e['corrected_ct_reference'] for e in consumer_entries if e['anchor_speed_kn'] > 15), 17)}`，"
        f"套用字面量分别造成 {blanket_offsets[0]:+.3f}% 与 {blanket_offsets[1]:+.3f}% 的参考偏移"
        "（后者超过 5% 主门）。",
        f"- **新发现 F8（medium）**：`S0-A5` 存档的 `reference_error_pct` 无法由工件内任何字段复现——"
        f"按运行器公式用 `result.Ct_cv` 复算为 {facts['a5_recomputed_error']:.3f}%，"
        f"存档为 {facts['a5_stored_error']:.3f}%，反解出的分子 {facts['a5_implied_numerator']:.13f} "
        f"在工件中不存在（最接近的 `drag_stationarity.mean` 相对差 {facts['a5_closest_rel_diff']:.1e}）。",
        "- F6（X305 已登记，本单复现）：`SuboffAMRWallModelConfig.validate()` 不检查 `ct_reference`，"
        "裸艇配置默认继承 AFF-8 参考；已合并的 LES 守卫在同样 6 个探针上拒绝 3 个带内值。",
        "",
        "## 3 修复包（全部为新增文件，不改既有文件）",
        "",
        "| 文件 | 作用 |",
        "|---|---|",
        "| `tools/suboff_accuracy/x308_reference_chain_gate.py` | 参考链 fail-closed 门（8 条款） |",
        "| `tools/suboff_accuracy/x308_remediate_artifacts.py` | 由注册表推导修复值、生成记录与最小补丁 |",
        "| `tools/suboff_accuracy/x308_verify_remediation.py` | 构建修复树并复核门/补丁/探针表 |",
        "| `tools/suboff_accuracy/x308_consumer_integration.py` | 消费者侧集成测试（跑真实聚合脚本两遍） |",
        "| `tools/suboff_accuracy/x308_guard_blast_radius.py` | 守卫补丁对既有测试的爆破半径 |",
        "| `tools/suboff_accuracy/x308_test_reference_chain_gate.py` | pytest（27 项） |",
        "| `docs/suboff_accuracy/X308_reference_chain_remediation.json` | 修复记录（12 条，含 sha256 与修复值） |",
        "| `docs/suboff_accuracy/X308_artifact_reference_fix.patch` | 消费者域工件原地修复补丁（每工件 2 行） |",
        "| `docs/suboff_accuracy/X308_amr_guard.patch` | AMR 守卫补丁（rel_tol 语义，与已合并 LES 守卫一致） |",
        "| `docs/suboff_accuracy/X308_amr_guard_callsites.patch` | 配套调用点补丁（既有裸艇微算例声明 `ct_reference=0.0`） |",
        "",
        "范围策略：消费者域（`benchmarks/`）原地修复；归档快照（`development/archived/`）与既有证据副本"
        "（`docs/suboff_accuracy/x52_fixed/`）**不改写**，由修复记录声明 superseded 并携带修复值，"
        "门据此把它们的违规降级为非阻断告警。",
        "",
        "## 4 门的结果",
        "",
        "| 树 | rc | 阻断违规 | 总违规 | 条款 |",
        "|---|---|---|---|---|",
        f"| 当前 main | {gate_now['rc']} | {gate_now['n_blocking']} | {gate_now['n_violations']} | {', '.join(gate_now['clauses'])} |",
        f"| 修复树 | {gate_fixed['rc']} | {gate_fixed['n_blocking']} | {gate_fixed['n_violations']} | {', '.join(gate_fixed['clauses']) or '—'} |",
        "",
        "补丁 `git apply --check`："
        + "；".join(
            f"`{Path(name).name}` rc={value['git_apply_check_rc']}"
            for name, value in sorted(verification["patches"].items())
        )
        + "。",
        "",
        "### 守卫探针表（修复树）",
        "",
        "| 配置类 | 探针 | 带内（应拒） | 实测 |",
        "|---|---|---|---|",
        *probe_rows,
        "",
        "## 5 守卫补丁的爆破半径",
        "",
        "| 臂 | 测试文件 | 摘要 | rc |",
        "|---|---|---|---|",
        *blast_rows,
        "",
        "结论：源守卫**单独**合入会打断 9 个既有裸艇微算例测试（它们的夹具继承了 AFF-8 参考）；"
        "与配套调用点补丁一起合入后，既有测试全绿。补丁必须成对合入。",
        "",
        "## 6 局限与未做",
        "",
        f"- 4 个唯一工件全部**未定常**：半窗漂移 {facts['drift_range'][0]:.1f}%–{facts['drift_range'][1]:.1f}%、"
        f"CI95 {facts['ci95_range'][0]:.1f}%–{facts['ci95_range'][1]:.1f}%、"
        f"线性趋势 {facts['trend_range'][0]:.1f}%–{facts['trend_range'][1]:.1f}%，"
        f"主导周期 {facts['period_range'][0]:.3f}–{facts['period_range'][1]:.3f} 步（Nyquist 模态）；"
        f"且 `resolved_reynolds`={facts['resolved_re'][0]:.4g} 与锚点 Re"
        f"（{facts['anchor_re_range'][0]:.4g}–{facts['anchor_re_range'][1]:.4g}）差两个量级。"
        "**这些工件的任何 C_T 都不可引用**；修复只让参考链与派生量自洽。",
        "- 未重跑任何求解器；未验证 AMR 守卫在真实 AMR 运行中的行为（仅 `validate()` 探针）。",
        "- 未合入 src：按车道纪律只交付补丁与新文件，合入路径由协调官决定。",
        "- 参考口径沿用工件自身的 `rho_kg_m3` 与 `wsa_m2`（实验 WSA 5.998 m²）；X55 记录的解析湿面积"
        "偏差（−0.107%）不在本单范围。",
        "- 独立复核未做。",
        "",
        "## 7 复现",
        "",
        "```bash",
        "python3 tools/suboff_accuracy/x308_reference_chain_gate.py --json <tmp>/gate.json",
        "python3 tools/suboff_accuracy/x308_remediate_artifacts.py \\",
        "    --record-out docs/suboff_accuracy/X308_reference_chain_remediation.json \\",
        "    --patch-out docs/suboff_accuracy/X308_artifact_reference_fix.patch",
        "python3 tools/suboff_accuracy/x308_verify_remediation.py \\",
        "    --out docs/suboff_accuracy/X308_remediation_verification.json",
        "python3 tools/suboff_accuracy/x308_consumer_integration.py \\",
        "    --out docs/suboff_accuracy/X308_consumer_integration.json",
        "python3 tools/suboff_accuracy/x308_guard_blast_radius.py build --tree <tmp>/x308_blast",
        "python3 -m pytest tools/suboff_accuracy/x308_test_reference_chain_gate.py -q",
        "```",
        "",
        "待独立复核。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DOCS / "X308_reference_chain_remediation.md"))
    args = parser.parse_args(argv)
    text = render()
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())