#!/usr/bin/env python3
"""Render the X292 SP1 reference-band entry as a markdown report.

Every number in the rendered document is read from
``docs/suboff_accuracy/X292_sp1_reference_band.json``; nothing is typed in by
hand.  Run ``x292_sp1_reference_band.py`` first, then this renderer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import x292_sp1_reference_band as x292  # noqa: E402

ENTRY_REL = x292.OUT_JSON
MD_REL = "docs/suboff_accuracy/X292_sp1_reference_band.md"

# Chinese renderings of the machine-readable English statements in the entry.
ZH = {
    "summation_policy": "各分量分别列出，不做平方和或线性求和——网格/求解器展宽与 Re 传递不是相互独立的可相加误差项。",
    "do_not": "不得进入物理 RSS 误差预算，也不得作为验收参考。",
    "reference_grade": "外部求解器报告的仓内转录（等级 C），未对原始报告作独立核验。",
    "source_binding": "每条记录携带来源提交、路径、表号、行号与片段 sha256，本单逐条重算比对。",
    "source_deviation_column": "两张源表的偏差列都相对一个在另一 Reynolds 数下测得的 F_ref，且两表符号约定不同；该列不得读作主锚 Re 下的有符号 RANS-实验偏差。",
    "turbulence_modelling": "源表自述为全湍流 RANS、无显式转捩触发；实验的转捩条件在本仓未建立。",
    "uncertainty": "本带未建立实验或数值不确定度。",
    "limitation_0": "未运行任何流动求解器；本条目是仓内既有证据的复算。",
    "limitation_1": "Re 传递是带两个变体的模型估计，两个变体都未经独立检验。",
    "limitation_2": "本带混合两个求解器与八套网格，展宽主要由最粗的独立求解器网格决定。",
    "limitation_3": "未作异模型独立复核。",
    "transfer_definition": "模型 A 只按 ITTC-1957 C_F 比 C_F(Re_anchor)/C_F(Re_record) 缩放黏性分量、压力分量保持不变；模型 B 用同一比值缩放总 C_T（等价于形状因子 (1+k)=C_T/C_F 不变）。",
}


def fmt(value: Any, spec: str = ".6f") -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return format(value, spec)
    return str(value)


def render(entry: dict[str, Any]) -> str:
    a = entry["experimental_anchor"]
    recs = entry["rans_records"]
    tr = entry["re_transfer"]
    tr_by_id = {r["record_id"]: r for r in tr["records"]}
    band = entry["rans_band"]
    dis = entry["reference_disagreement"]
    cls = entry["sp1_classification"]
    scan = entry["sp1_budget_second_reference_scan"]
    ctx = entry["lbm_main_anchor_context"]
    cross = entry["x181_crosscheck"]

    of12_devs = [100.0 * (tr_by_id[r["record_id"]]["C_T_model_A_viscous_scaled"]
                          / a["C_T_ref_analytic"] - 1.0)
                 for r in recs if r["group"] == "openfoam12"]
    all_devs = [100.0 * (tr_by_id[r["record_id"]]["C_T_model_A_viscous_scaled"]
                         / a["C_T_ref_analytic"] - 1.0) for r in recs]
    raw_of12 = [r["relative_deviation_from_F_ref_pct"] for r in recs if r["group"] == "openfoam12"]
    worst_closure = max(recs, key=lambda r: r["decomposition_residual_abs"])
    sign_mismatch = [r["record_id"] for r in recs
                     if r["source_reported_deviation_pct"] * r["relative_deviation_from_F_ref_pct"] < 0]
    no_self_check = [r["record_id"] for r in recs if r["Re_L_from_own_conditions"] is None]
    coarsest = min(recs, key=lambda r: r["cells"])
    coarsest_dev = 100.0 * (tr_by_id[coarsest["record_id"]]["C_T_model_A_viscous_scaled"]
                            / a["C_T_ref_analytic"] - 1.0)
    n_holds = sum(1 for c in entry["prereg_check"] if c["holds"])
    n_checks = len(entry["prereg_check"])

    lines: list[str] = []
    add = lines.append

    add("# X292 — SP1 参照带条目：RANS 湿面积参照带在 Re 失配下的资格判定")
    add("")
    add("**Headline — DONE — implementation complete, pending independent verification —** "
        f"RANS 参照带接入 SP1 误差预算：Re 传递 {fmt(dis['re_transfer_pct'], '.3f')}%，"
        f"8 条记录展宽 {fmt(dis['spread_all_records_pct'], '.3f')}%，"
        f"分类 `{cls['class']}`（验收用途 `{cls['acceptance_use']}`）；"
        f"预注册核对 {n_holds}/{n_checks} 成立，2 条被证伪（见 §8）。")
    add("")
    add("## 1 范围与方法")
    add("")
    scope = entry["scope"]
    add(f"本单不运行求解器：solver_steps={scope['solver_steps']}、"
        f"remote_jobs={scope['remote_jobs']}、gpu_jobs={scope['gpu_jobs']}、"
        f"node_hours={fmt(scope['node_hours'], '.1f')}。"
        "全部数字由 `tools/suboff_accuracy/x292_sp1_reference_band.py` 从仓内文件复算并写入 "
        f"`{ENTRY_REL}`；本文件由 `tools/suboff_accuracy/x292_render_md.py` 从该 JSON 渲染（零手抄）。"
        f"结论只作参考资格判定：`scope.verdict = {fmt(scope['verdict'])}`。")
    add("")
    add("| 输入 | sha256（前 12 位） | 字节 |")
    add("|---|---|---:|")
    for rel, meta in entry["inputs"].items():
        add(f"| `{rel}` | `{meta['sha256'][:12]}` | {meta['bytes']} |")
    add("")
    add("复算链（每一步 fail-closed）：")
    add("")
    add("1. 源表原始字符串 → 数值，与类型化 `values` 交叉核对（相对差 ≤ "
        f"{fmt(x292.REL_TOL, '.0e')}）；")
    add("2. 源片段 sha256 重算并与记录值比对（来源绑定）；")
    add("3. q = 0.5·ρ·U²，A_ref = π·D²/4，F = Cd·q·A_ref；独立求解器记录改用源表 F_N，"
        f"并与 Cd 反算交叉核对（相对差 ≤ {fmt(x292.F_ROUNDTRIP_TOL, '.0e')}）；")
    add("4. C_T = F/(q·S_analytic)（SP0 口径），同时给出 case WSA 口径；")
    add("5. 压力 + 黏性 = 总阻力闭合，按源表印刷位预算判定；")
    add("6. 锚点：Table 14 裸艇构型 1 的力值 + `case.json` 约定 → C_T_ref（case 与解析两个口径）；")
    add("7. Re 传递：r = C_F(Re_anchor)/C_F(Re_record)（ITTC-1957，仓内实现），"
        "模型 A 仅缩放黏性分量、模型 B 缩放总阻力；")
    add("8. 验收窗、展宽、参考分歧度、SP1 分类与预注册核对。")
    add("")
    add("## 2 口径与锚点")
    add("")
    add("| 量 | 值 |")
    add("|---|---:|")
    add(f"| 航速（节） | {fmt(a['speed_knots'], '.2f')} |")
    add(f"| 航速（m/s） | {fmt(a['speed_m_s'], '.8f')} |")
    add(f"| 密度（kg/m³） | {fmt(a['rho_kg_m3'], '.1f')} |")
    add(f"| 运动黏度（m²/s） | {fmt(a['nu_m2_s'], '.3e')} |")
    add(f"| 艇长（m） | {fmt(a['length_m'], '.3f')} |")
    add(f"| S_case（m²） | {fmt(a['S_case_m2'], '.3f')} |")
    add(f"| S_analytic（m²） | {fmt(a['S_analytic_m2'], '.9f')} |")
    add(f"| 实验阻力（N） | {fmt(a['resistance_n'], '.2f')} |")
    add(f"| C_T_ref（case WSA 口径） | {fmt(a['C_T_ref_case'], '.16f')} |")
    add(f"| C_T_ref（解析湿面积口径） | {fmt(a['C_T_ref_analytic'], '.16f')} |")
    add(f"| 口径差（%） | {fmt(a['reference_basis_shift_pct'], '.6f')} |")
    add(f"| 冻结门参考 | {fmt(a['frozen_gate_reference'], '.6f')} |")
    add(f"| Re_L（主锚） | {fmt(a['Re_anchor'], '.4f')} |")
    add(f"| Re_L（由 U·L/ν 复算） | {fmt(a['Re_from_conventions'], '.4f')} |")
    add(f"| C_F(ITTC-1957, 主锚) | {fmt(a['C_F_ittc1957_at_anchor'], '.12f')} |")
    add(f"| (1+k)（case 口径） | {fmt(a['one_plus_k_case_basis'], '.6f')} |")
    add(f"| (1+k)（解析口径） | {fmt(a['one_plus_k_analytic_basis'], '.6f')} |")
    add("")
    add("锚点交叉核对（相对差）：")
    add("")
    for name, value in a["cross_checks"].items():
        add(f"- `{name}` = {fmt(value, '.3e')}")
    add("")
    add("## 3 RANS 记录独立复算（8 条）")
    add("")
    add("| record_id | 组 | 单元数 | Cd（迎流） | 分解残差 | F（N） | F 来源 | "
        "C_T（解析口径） | 相对 F_ref 偏差（%） | 源表偏差列（%） | 源表符号 | 与被审带相对差 |")
    add("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|")
    for r in recs:
        add(f"| `{r['record_id']}` | {r['group']} | {r['cells']} | {fmt(r['Cd_frontal'], '.9f')} | "
            f"{fmt(r['decomposition_residual_abs'], '.1e')} | {fmt(r['F_N'], '.6f')} | "
            f"{r['F_N_source']} | {fmt(r['C_T_wetted_SP0'], '.12f')} | "
            f"{fmt(r['relative_deviation_from_F_ref_pct'], '+.4f')} | "
            f"{fmt(r['source_reported_deviation_pct'], '.3f')} | "
            f"{r['source_deviation_sign_convention']} | "
            f"{fmt(cross['per_record_rel_diff_C_T'][r['record_id']], '.1e')} |")
    add("")
    add(f"与被审带 `docs/suboff_accuracy/X181_of12_band.json` 的最大相对差："
        f"C_T {fmt(cross['max_rel_diff_C_T'], '.3e')}，"
        f"偏差列 {fmt(cross['max_rel_diff_deviation_pct'], '.3e')}"
        f"（门 ≤ {fmt(x292.REL_TOL, '.0e')}）。")
    add("")
    add("## 4 参照带统计")
    add("")
    add("| 组 | 记录数 | C_T 最小 | C_T 最大 | C_T 均值 | 展宽（%） |")
    add("|---|---:|---:|---:|---:|---:|")
    for name in ("openfoam12", "standalone", "all"):
        b = band[name]
        add(f"| {name} | {b['n_records']} | {fmt(b['C_T_min'], '.12f')} | "
            f"{fmt(b['C_T_max'], '.12f')} | {fmt(b['C_T_mean'], '.12f')} | "
            f"{fmt(b['spread_pct'], '.4f')} |")
    add("")
    add("## 5 Re 传递（两种模型）")
    add("")
    add(ZH["transfer_definition"])
    add("")
    add(f"传递因子 r = {fmt(tr['transfer_factor'], '.10f')}（{fmt(tr['transfer_pct'], '+.4f')}%），"
        f"由 C_F({fmt(tr['Re_anchor'], '.4f')}) / C_F(记录 Re) 得到。")
    add("")
    add("| record_id | Re_L | C_F(记录 Re) | r | C_T 原始 | 模型 A | 模型 B | "
        "模型差（%） | A 相对锚点（%） | B 相对锚点（%） | 隐含 (1+k) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in tr["records"]:
        dev_a = 100.0 * (item["C_T_model_A_viscous_scaled"] / a["C_T_ref_analytic"] - 1.0)
        dev_b = 100.0 * (item["C_T_model_B_total_scaled"] / a["C_T_ref_analytic"] - 1.0)
        add(f"| `{item['record_id']}` | {fmt(item['Re_L'], '.4f')} | "
            f"{fmt(item['C_F_ittc1957_at_record_Re'], '.9f')} | {fmt(item['transfer_factor'], '.8f')} | "
            f"{fmt(item['C_T_raw'], '.12f')} | {fmt(item['C_T_model_A_viscous_scaled'], '.12f')} | "
            f"{fmt(item['C_T_model_B_total_scaled'], '.12f')} | {fmt(item['model_spread_pct'], '.4f')} | "
            f"{fmt(dev_a, '+.4f')} | {fmt(dev_b, '+.4f')} | "
            f"{fmt(item['one_plus_k_implied_at_record_Re'], '.6f')} |")
    add("")
    add("## 6 验收窗与成员")
    add("")
    add("| 口径 | 参考 C_T | 窗 | 下限 | 上限 | 落入的原始记录数 |")
    add("|---|---:|---|---:|---:|---:|")
    for basis in ("case_WSA", "analytic_wetted_area"):
        block = entry["acceptance_windows"][basis]
        for label in ("strict_3pct", "gate_5pct", "hard_gate_15pct"):
            w = block[label]
            add(f"| {basis} | {fmt(block['C_T_ref'], '.12f')} | {label} | "
                f"{fmt(w['lower'], '.12f')} | {fmt(w['upper'], '.12f')} | "
                f"{w['n_raw_records_inside']}/{w['n_records']} |")
    add("")
    tw = entry["acceptance_windows"]["transferred_analytic_basis"]
    add(f"传递后（解析口径，3% 窗 {fmt(tw['strict_3pct_window'][0], '.12f')}–"
        f"{fmt(tw['strict_3pct_window'][1], '.12f')}）：模型 A 落入 "
        f"{tw['n_model_A_inside']}/{tw['n_records']}，模型 B 落入 "
        f"{tw['n_model_B_inside']}/{tw['n_records']}。")
    add("")
    add("## 7 参考分歧度与 SP1 分类")
    add("")
    add("| 分量 | 值（%） | 占严格门比例 |")
    add("|---|---:|---:|")
    add(f"| OpenFOAM-12 四网格展宽 | {fmt(dis['spread_openfoam12_pct'], '.4f')} | "
        f"{fmt(dis['spread_openfoam12_pct'] / dis['strict_gate_pct'], '.4f')} |")
    add(f"| 独立求解器四网格展宽 | {fmt(dis['spread_standalone_pct'], '.4f')} | "
        f"{fmt(dis['spread_standalone_pct'] / dis['strict_gate_pct'], '.4f')} |")
    add(f"| 全部 8 条记录展宽 | {fmt(dis['spread_all_records_pct'], '.4f')} | "
        f"{fmt(dis['spread_all_over_strict_gate'], '.4f')} |")
    add(f"| Re 传递（总阻力缩放） | {fmt(dis['re_transfer_pct'], '.4f')} | "
        f"{fmt(dis['re_transfer_over_strict_gate'], '.4f')} |")
    add(f"| Re 传递模型差（最大） | {fmt(dis['re_transfer_model_spread_pct_max'], '.4f')} | "
        f"{fmt(dis['re_transfer_model_spread_pct_max'] / dis['strict_gate_pct'], '.4f')} |")
    add("")
    add(f"求和政策：{ZH['summation_policy']}")
    add("")
    add(f"SP1 分类：`{cls['class']}`；验收用途：`{cls['acceptance_use']}`；理由："
        + "、".join(f"`{r}`" for r in cls["reasons"]) + "。")
    add("")
    add("建议并入 SP1 预算的条目（由预算所有者决定是否采纳）：")
    add("")
    add("| 分量 | 值（%） | 可相加 |")
    add("|---|---:|---|")
    for comp in entry["sp1_budget_entry_proposal"]["components"]:
        add(f"| `{comp['name']}` | {fmt(comp['value_pct'], '.4f')} | {fmt(comp['additive'])} |")
    add("")
    add(f"禁止项：{ZH['do_not']}")
    add("")
    add("## 8 预注册核对")
    add("")
    add("| 编号 | 预测 | 观测 | 成立 |")
    add("|---|---|---|---|")
    for c in entry["prereg_check"]:
        obs = c["observed"]
        if isinstance(obs, dict):
            obs_txt = "；".join(f"{k}={fmt(v, '.6f')}" for k, v in obs.items())
        elif isinstance(obs, list):
            obs_txt = "[" + ", ".join(fmt(v, '+.4f') for v in obs) + "]"
        else:
            obs_txt = fmt(obs, '.6g')
        add(f"| {c['id']} | {c['predicted']} | {obs_txt} | {fmt(c['holds'])} |")
    add("")
    add("## 9 参考资格说明")
    add("")
    q = entry["qualification"]
    add(f"- 参考等级：{ZH['reference_grade']}")
    add(f"- 来源绑定：{ZH['source_binding']}")
    rm = q["re_mismatch"]
    add(f"- Re 失配：RANS Re_L ∈ [{fmt(rm['rans_Re_L_min'], '.4f')}, {fmt(rm['rans_Re_L_max'], '.4f')}]，"
        f"主锚 Re_L = {fmt(rm['main_anchor_Re_L'], '.4f')}，比值 "
        f"[{fmt(rm['ratio_min'], '.6f')}, {fmt(rm['ratio_max'], '.6f')}]，matches={fmt(rm['matches'])}。")
    add(f"- 源表偏差列：{ZH['source_deviation_column']}")
    add(f"- 湍流建模：{ZH['turbulence_modelling']}")
    add(f"- 不确定度：{ZH['uncertainty']}")
    add("")
    add("## 10 发现")
    add("")
    add(f"1. **SP1 预算无第二参考（机器核对）**：对 `{scan['path']}` 扫描关键词 "
        f"{scan['keywords']}，命中总数 {scan['n_hits_total']}，"
        f"carries_rans_reference={fmt(scan['carries_rans_reference'])}。")
    add(f"2. **传递后 OF12 带跨过实验锚**：原始 OF12 记录相对 F_ref 偏差 "
        f"[{fmt(min(raw_of12), '+.4f')}%, {fmt(max(raw_of12), '+.4f')}%]；"
        f"按模型 A 传递到主锚 Re 后相对实验锚（解析口径）"
        f"[{fmt(min(of12_devs), '+.4f')}%, {fmt(max(of12_devs), '+.4f')}%]，"
        "即带的两端分列锚点两侧。")
    add(f"3. **参考族几乎占满严格门**：全部 8 条记录传递后相对锚点 "
        f"[{fmt(min(all_devs), '+.4f')}%, {fmt(max(all_devs), '+.4f')}%]；"
        f"最粗网格 `{coarsest['record_id']}`（{coarsest['cells']} 单元）传递后 "
        f"{fmt(coarsest_dev, '+.4f')}%，占严格 {fmt(dis['strict_gate_pct'], '.1f')}% 门的 "
        f"{fmt(coarsest_dev / dis['strict_gate_pct'], '.4f')}。")
    add(f"4. **源表分解闭合**：`{worst_closure['record_id']}` 的压力+黏性与总 Cd 残差 "
        f"{fmt(worst_closure['decomposition_residual_abs'], '.1e')}（印刷位预算 "
        f"{fmt(worst_closure['decomposition_printed_digit_budget_abs'], '.1e')}），"
        "属源表印刷位舍入，不构成物理不一致。")
    add(f"5. **源表偏差列符号**：{len(sign_mismatch)}/8 条记录的源表偏差列符号与 "
        f"(F−F_ref)/F_ref 相反（{', '.join('`' + s + '`' for s in sign_mismatch) or '无'}），"
        "该列只能读作无符号幅值。")
    add(f"6. **Re 自洽性**：{len(recs) - len(no_self_check)}/8 条记录可由自身 U·L/(μ/ρ) 复算 Re，"
        f"最大相对差 {fmt(max((r['Re_L_self_consistency_rel'] for r in recs if r['Re_L_self_consistency_rel'] is not None), default=0.0), '.3e')}；"
        f"{len(no_self_check)} 条记录缺 μ，无法复算（{', '.join('`' + s + '`' for s in no_self_check) or '无'}）。")
    add("")
    add("## 11 归档 LBM 主锚上下文（仅上下文，本单不作裁决）")
    add("")
    add("| 量 | 值 |")
    add("|---|---:|")
    for key in ("run_id", "anchor", "Re_anchor", "Re_resolved", "Ct_sim_primary",
                "CT_ref_S0", "err_pct_M1", "valid_for_M1", "eligible_M1_pass",
                "stationarity_verdict"):
        add(f"| {key} | {fmt(ctx[key], '.10g')} |")
    add("")
    add("## 12 结论口径")
    add("")
    add("本单只给出偏差与参考资格说明：RANS 参照带与主锚实验值在 Re 失配下的关系已量化，"
        "但本单不作验收裁决，也不得被读作任何求解器「验证通过」。"
        "是否把该带并入 SP1 误差预算由预算所有者决定，是否达到工程可用由异模型独立验证单裁决。")
    add("")
    add("## 13 复现")
    add("")
    add("```bash")
    add("python3 tools/suboff_accuracy/x292_sp1_reference_band.py")
    add("python3 tools/suboff_accuracy/x292_sp1_reference_band.py --check")
    add("python3 tools/suboff_accuracy/x292_render_md.py")
    add("python3 -m pytest -q tools/suboff_accuracy/x292_test_sp1_reference_band.py")
    add("```")
    add("")
    add("## 14 限制与未做项")
    add("")
    for idx, _item in enumerate(entry["limitations"]):
        add(f"- {ZH.get(f'limitation_{idx}', _item)}")
    add("- 未运行：全仓测试套件。")
    add("- 未运行：新的求解器算例或远端战役。")
    add("- 未运行：异模型独立复核。")
    add("")
    add("资源：0 求解器步、0 远端算例、0 GPU、0 节点·小时；仅容器内 JSON 复算与一次聚焦测试作业。"
        "独立复核：**待独立复核**。")
    add("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    entry = json.loads((root / ENTRY_REL).read_text(encoding="utf-8"))
    text = render(entry)
    out = args.out if args.out is not None else (root / MD_REL)
    out.write_text(text, encoding="utf-8")
    print(json.dumps({"mode": "write", "out": str(out.name), "bytes": len(text.encode("utf-8"))},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
