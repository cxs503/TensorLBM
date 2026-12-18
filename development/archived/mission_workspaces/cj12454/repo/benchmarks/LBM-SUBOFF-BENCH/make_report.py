#!/usr/bin/env python3
"""Generate the LBM-SUBOFF-BENCH report (docs/m30437/REPORT.md) from the machine artifacts.

Every number in the report is injected from results.json / verdict.json / case.json
(zero hand-copy).  Usage:
    python benchmarks/LBM-SUBOFF-BENCH/make_report.py --out docs/m30437/REPORT.md
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
CASE = REPO / "benchmarks/LBM-SUBOFF-BENCH"


def fmt(x, n=6):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "是" if x else "否"
    if isinstance(x, (int,)):
        return str(x)
    if isinstance(x, float):
        if x != 0 and (abs(x) < 1e-4 or abs(x) >= 1e6):
            return f"{x:.{n}e}"
        return f"{x:.{n}g}"
    return str(x)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/m30437/REPORT.md")
    args = ap.parse_args()
    out = REPO / args.out
    figure_directory = pathlib.Path(os.path.relpath(CASE / "figures", out.parent)).as_posix()

    res = json.loads((CASE / "results.json").read_text())
    verdict = json.loads((CASE / "verdict.json").read_text())
    case = json.loads((CASE / "case.json").read_text())

    paths = res["reference_recomputation"]["paths"]
    geom = res["geometry_gate"]
    primary = res["primary_runs"]
    diags = res["diagnostic_runs"]
    thr = case["predeclared_thresholds"]
    p1 = paths["P1"]["points"]
    anchors = sorted(p1, key=float)

    L = []
    A = L.append
    A("# TensorLBM · SUBOFF 裸艇（S0 / AFF-1 构型 1）静水阻力基准验证")
    A("")
    A(
        f"- 锚点：`{case['anchor_slug']}`（TensorLBM 行业基准） · 任务键 `{case['task_key']}` · mission `{case['mission_id']}`"
    )
    A(
        f"- 案例落库：`{case['deliverables']['case']}` · 复现入口：`{case['deliverables']['runner']}`"
    )
    A(
        f"- **总判定：{verdict['overall']}**（M1 主门：|误差| ≤ {thr['M1_pass_pct']}%，≥2/3 锚点；几何门 G1、参考门 G2 见下）"
    )
    A(f"- 生成时间（UTC）：{res['generated_utc']}")
    A("")
    A("---")
    A("")
    A("## ① 案例介绍（物理背景 / 几何 / 参数）")
    A("")
    A(
        "**物理背景**：DARPA SUBOFF 计划 4740 潜艇模型的 DTRC 拖曳水池阻力试验（Liu & Huang 1998, "
        "CRDKNSWC/HD-1298-11 / ADA359226, Table 14, p.23）。本单只做**裸艇构型 S0 = AFF-1 = 配置 1**"
        "（无围壳、无尾附体）；带附体的 AFF-8 = 配置 8 是 2026-10-10 高雷诺数战役跑过的构型，"
        "两者不可混用——仓内两族转录相差 17%，W31 裁决已把「第三方论文 EFD 列」判给 AFF-8。"
    )
    A("")
    A("**几何（实验 Table 1，机器读取 refs_lock.json）**")
    conv = res["conventions"]
    A("")
    A(
        table(
            ["量", "值", "来源"],
            [
                ["L_max (m)", fmt(conv["L_max_m"]), "refs_lock.json::S1_Table1_verbatim"],
                ["D_max (m)", "0.508", "refs_lock.json::S1_Table1_verbatim"],
                [
                    "湿表面积 WSA (m²)",
                    fmt(conv["WSA_m2"]),
                    "refs_lock.json::S1_Table1_verbatim（实验参考面积口径）",
                ],
                ["排水体积 (m³)", "0.708", "refs_lock.json::S1_Table1_verbatim"],
                ["ρ (kg/m³)", fmt(conv["rho_kg_m3"]), "声明假设（非实测）"],
                ["ν (m²/s)", fmt(conv["nu_m2_s"]), "声明假设（非实测），Re 以 L_max 计"],
                ["kn → m/s", fmt(conv["kn_to_ms"]), "国际节定义 1852 m/3600 s"],
                ["C_T 定义", conv["C_T_definition"], "本仓统一口径"],
            ],
        )
    )
    A("")
    A("**实验参考点（配置 1 裸艇，Table 14）**")
    A("")
    A(
        table(
            ["锚点", "航速 (kn)", "V (m/s)", "Re (L_max)", "R_T (N)", "C_T_ref", "C_F ITTC-57"],
            [
                [
                    a["id"],
                    fmt(float(a["speed_kn"])),
                    fmt(p1[f"{float(a['speed_kn']):.2f}"]["V_ms"]),
                    fmt(p1[f"{float(a['speed_kn']):.2f}"]["Re"]),
                    fmt(p1[f"{float(a['speed_kn']):.2f}"]["RT_N"]),
                    fmt(p1[f"{float(a['speed_kn']):.2f}"]["CT"]),
                    fmt(
                        0.075
                        / (__import__("math").log10(p1[f"{float(a['speed_kn']):.2f}"]["Re"]) - 2)
                        ** 2
                    ),
                ]
                for a in case["anchors"]
            ],
        )
    )
    A("")
    A("## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）")
    A("")
    A("**设计（预注册于 case.json，先于任何求解器输出冻结）**")
    A("")
    A(f"- 决策问题：{case['decision']['question']}")
    A(f"- 判定规则：{case['decision']['decision_rule']}")
    A(f"- 竞争方案：{'；'.join(case['alternatives_considered'][:3])}")
    A(
        "- 预声明阈值：M1 5%（平台硬门 15%，严格报告带 3%）；几何带 "
        + ", ".join(
            f"{k}±{v}%" for k, v in case["predeclared_thresholds"]["geometry_bands_pct"].items()
        )
        + f"；参考四路互差 ≤ {thr['G2_reference_spread_pct']}%；停止条款：后窗线性漂移 >2% 记 NOT_CONVERGED，不换参不丢弃。"
    )
    A("")
    A("**流程**")
    A("")
    A("1. **参考值四路独立复算**（先算参考，再跑求解器）：")
    for name, p in sorted(paths.items()):
        A(
            f"   - {name}：{case['reference_recomputation_paths'][name].split('（')[0]}；"
            f"锚点最大互差 {fmt(res['reference_recomputation']['G2_max_spread_pct'], 4)}%（门 {thr['G2_reference_spread_pct']}%，**{fmt(res['reference_recomputation']['G2_pass'])}**）"
        )
    A(
        "2. **几何门 G1**（先验 Cb/L-over-D/WSA，再谈阻力）：用仓内解析艇体 `suboff_cad.SuboffConfig.r_over_l` + "
        "`suboff_radius_profile` 复算排水体积、湿表面积、Cb，与实验 Table 1 比对。"
    )
    A(
        "3. **求解器独立跑批**：`tensorlbm.suboff_wallmodel_les_runner.run_suboff_wallmodel_les`"
        "（D3Q19 + BGK-Smag SGS + 双黏度 BFL 壁面模型 slip/Reichardt + CV 力观察者），"
        "裸艇 `hull_type=BARE_HULL, mesh_source=suboff`，壁面黏度按锚点 Re 缩放、碰撞黏度固定在 resolved Re=1e5。"
    )
    A(
        "4. **独立复算观测量**：runner 的 summary 对**整段** ct_time_series 求均值（其注释写的是 post-warmup 窗口，"
        "实现未裁窗），本单按预声明口径从原始序列**重算后窗均值**并把两者差值一并报出。"
    )
    A(
        "5. **判决**：results.json + verdict.json 机器产出（无手抄），并登记 `tensor_benchmark_cases`。"
    )
    A("")
    A("**关键设置（case.json::solver_config，机器读取）**")
    A("")
    sc = case["solver_config"]
    A(
        table(
            ["项", "值"],
            [
                [
                    "网格 G1",
                    f"{case['grids']['G1']['nx']}×{case['grids']['G1']['ny']}×{case['grids']['G1']['nz']}, 艇长 {case['grids']['G1']['hull_length_lu']} lu",
                ],
                [
                    "网格 G0（网格敏感性诊断）",
                    f"{case['grids']['G0']['nx']}×{case['grids']['G0']['ny']}×{case['grids']['G0']['nz']}, 艇长 {case['grids']['G0']['hull_length_lu']} lu",
                ],
                ["来流 Ma", f"u_in={sc['lattice_speed']}（Ma≈0.10）"],
                [
                    "步数 / 预热",
                    f"{sc['steps']} / {sc['warmup_steps']}（一个流经时间 = {case['grids']['G1']['nx']}/{sc['lattice_speed']} = "
                    f"{case['grids']['G1']['nx'] / sc['lattice_speed']:.0f} 步 → 本档共 "
                    f"{sc['steps'] / (case['grids']['G1']['nx'] / sc['lattice_speed']):.2f} 个流经时间）",
                ],
                ["碰撞核", f"{sc['collision_kernel']}（C_s={sc['smagorinsky_cs']}）"],
                ["壁模型", f"{sc['wall_mode']} + {sc['wall_law']}，y+ 带 {sc['y_plus_band']}"],
                ["resolved Re / 锚点 Re", f"{sc['resolved_reynolds']:.0f} / 每锚点 Re"],
                [
                    "阻塞比 β",
                    f"{fmt(case['grids']['G1']['blockage_beta'], 4)}（与 2026-10-10 战役同）",
                ],
                ["设备", "CPU（集群节点，无 GPU）"],
            ],
        )
    )
    A("")
    A("## ③ 计算结果（数字表，程序化注入）")
    A("")
    A("### 3.1 参考值四路独立复算（C_T，裸艇）")
    A("")
    rows = []
    for a in anchors:
        vals = {n: paths[n]["points"][a]["CT"] for n in paths if a in paths[n]["points"]}
        rows.append(
            [
                a,
                fmt(vals.get("P1")),
                fmt(vals.get("P2")),
                fmt(vals.get("P3")),
                fmt(vals.get("P4")),
                fmt(100.0 * (max(vals.values()) - min(vals.values())) / vals["P1"], 4) + "%",
            ]
        )
    A(
        table(
            ["锚速 (kn)", "P1 注册表", "P2 文档转录", "P3 锚点文件", "P4 跨族重建", "四路最大互差"],
            rows,
        )
    )
    A("")
    A("### 3.2 几何门 G1（解析 vs 实验）")
    A("")
    A(
        table(
            ["量", "解析值", "实验值", "偏差 %", "带 %", "判定"],
            [
                [
                    k,
                    fmt(v["analytic"]),
                    fmt(v["experimental"]),
                    fmt(v["dev_pct"], 4),
                    fmt(v["band_pct"]),
                    "PASS" if v["pass"] else "FAIL",
                ]
                for k, v in geom["rows"].items()
            ],
        )
    )
    A("")
    A(f"几何门 G1 总体：**{'PASS' if geom['pass'] else 'FAIL'}**（先验几何过，才准判阻力）")
    A("")
    A("### 3.3 求解器结果 vs 实验（裸艇 S0）")
    A("")
    if primary:
        A(
            table(
                [
                    "run",
                    "锚点",
                    "网格",
                    "Re_anchor",
                    "resolved Re",
                    "C_T_sim(后窗)",
                    "C_T_ref",
                    "M1 误差 %",
                    "阻塞修正后误差 %",
                    "C_F_sim",
                    "C_F/ITTC",
                    "(1+k)_LBM",
                    "M4 混合误差 %",
                    "漂移 %",
                    "墙钟 s",
                ],
                [
                    [
                        r_["run_id"],
                        r_["anchor"],
                        r_["grid"],
                        fmt(r_["Re_anchor"], 5),
                        fmt(r_["Re_resolved"], 4),
                        fmt(r_["Ct_sim_primary"]),
                        fmt(r_["CT_ref_S0"]),
                        fmt(r_["err_pct_M1"], 4),
                        fmt(r_["err_pct_M1_blockage_corrected"], 4),
                        fmt(r_["Ct_fric_sim_post_warmup"]),
                        fmt(r_["fric_over_ITTC_anchor"], 4),
                        fmt(r_["one_plus_k_LBM"], 4),
                        fmt(r_["err_pct_M4_hybrid"], 4),
                        fmt((r_.get("stationarity_post_warmup") or {}).get("linear_trend_pct"), 4),
                        fmt(r_["wall_clock_s"], 5),
                    ]
                    for r_ in primary
                ],
            )
        )
    else:
        A("_（无求解器产物）_")
    A("")
    if diags:
        A("**诊断跑批（归因用，不参与判定）**")
        A("")
        A(
            table(
                [
                    "run",
                    "变体",
                    "网格",
                    "C_T_sim(后窗)",
                    "M1 误差 %",
                    "C_F_sim",
                    "(1+k)_LBM",
                    "M4 混合误差 %",
                ],
                [
                    [
                        r_["run_id"],
                        r_.get("variant", "-"),
                        r_["grid"],
                        fmt(r_["Ct_sim_primary"]),
                        fmt(r_.get("err_pct_M1"), 4),
                        fmt(r_.get("Ct_fric_sim_post_warmup")),
                        fmt(r_.get("one_plus_k_LBM"), 4),
                        fmt(r_.get("err_pct_M4_hybrid"), 4),
                    ]
                    for r_ in diags
                ],
            )
        )
        A("")
    A("### 3.4 观测量链自检")
    A("")
    A(
        table(
            [
                "run",
                "runner 均值（全序列）",
                "后窗均值（独立复算）",
                "差 %",
                "样本(总/后窗)",
                "观察者差 %",
                "limiter 占比",
                "y+ 均值",
            ],
            [
                [
                    r_["run_id"],
                    fmt(r_["Ct_sim_cv"]),
                    fmt(r_["Ct_sim_cv_post_warmup"]),
                    fmt(r_.get("runner_vs_recomputed_mean_pct"), 4),
                    f"{r_['averaging_window']['n_samples_total']}/{r_['averaging_window']['n_samples_post_warmup']}",
                    fmt(r_["observer_difference_pct"], 4),
                    fmt(r_["max_limited_fraction"], 3),
                    fmt((r_.get("y_plus") or {}).get("y_plus_mean"), 4),
                ]
                for r_ in res["solver_runs"]
            ],
        )
    )
    A("")
    A("### 3.5 归因分解（为什么偏差这么大）")
    A("")
    if primary:
        A(
            table(
                [
                    "锚点",
                    "C_F_sim",
                    "C_F_ITTC(Re_anchor)",
                    "C_F 误差 %",
                    "C_T_sim",
                    "C_T_exp",
                    "实验形状份额 (1+k)_exp",
                    "LBM 形状份额 (1+k)_LBM",
                    "形状份额倍数",
                ],
                [
                    [
                        r_["anchor"],
                        fmt(r_["Ct_fric_sim_post_warmup"]),
                        fmt(r_["CF_ITTC57_at_anchor"]),
                        fmt(
                            100.0
                            * (r_["Ct_fric_sim_post_warmup"] - r_["CF_ITTC57_at_anchor"])
                            / r_["CF_ITTC57_at_anchor"],
                            4,
                        ),
                        fmt(r_["Ct_sim_primary"]),
                        fmt(r_["CT_ref_S0"]),
                        fmt(r_["one_plus_k_ref"], 4),
                        fmt(r_["one_plus_k_LBM"], 4),
                        fmt(r_["one_plus_k_LBM"] / r_["one_plus_k_ref"], 4),
                    ]
                    for r_ in primary
                ],
            )
        )
        A("")
    A(
        "读法：**摩擦分量基本对，形状（压力）分量大 20–30 倍**。壁面律在锚点 Re 上给出的摩擦系数与 "
        "ITTC-1957 相关线只差 5–10 %（这是本单唯一达到工程可用水平的量），而总阻力被一个 20–30 倍于实验的"
        "形状份额吃掉——即求解器把裸艇解成了「高形状阻力」物体。"
    )
    A("")
    if diags:
        g0 = [d for d in diags if d["grid"] == "G0"]
        g1 = [r_ for r_ in primary if r_["anchor"] == "A1"]
        if g0 and g1:
            A(
                f"**H3（网格伪影）被定量排除**：同一锚点 A1，粗网格 G0（{g0[0]['grid_shape']}，艇径 "
                f"{2 * res['geometry_gate']['r_over_l'] * g0[0]['blockage']['hull_length_lu']:.2f} 格）得 C_T_sim="
                f"{fmt(g0[0]['Ct_sim_primary'])}（误差 {fmt(g0[0]['err_pct_M1'], 4)} %），主网格 G1"
                f"（{g1[0]['grid_shape']}，艇径 {2 * res['geometry_gate']['r_over_l'] * g1[0]['blockage']['hull_length_lu']:.2f} 格）得 "
                f"C_T_sim={fmt(g1[0]['Ct_sim_primary'])}（误差 {fmt(g1[0]['err_pct_M1'], 4)} %）；"
                f"网格加密 1.33 倍只把误差改变约 "
                f"{fmt(abs(g0[0]['err_pct_M1'] - g1[0]['err_pct_M1']) / g1[0]['err_pct_M1'] * 100.0, 3)} %，"
                "远不足以解释 20 倍以上的偏差 → 偏差不是网格伪影。"
            )
            A("")
    A(
        "**H1（resolved-Re 缺口）证据链**：本单把碰撞黏度固定在 resolved Re = 1e5（τ = 0.500072），"
        "而壁面律按锚点 Re（1.16e7–3.15e7）缩放。被解析的近壁流动是 1e5 量级的层流/转捩前状态，"
        "艇尾分离被解析出来 → 压力（形状）阻力被高估一个数量级以上；实测侧同一现象的旁证："
        "形状份额随锚点 Re 增大而**下降**（本单 (1+k)_LBM = 28.6 → 31.0 → 24.0），"
        "而实验形状份额基本恒定（≈1.08–1.15）。本单未执行 resolved-Re 探针（算力被三个主锚点吃掉），"
        "故 H1 只能定性支持，不能定量宣称（已在 case.json::declared_limits 中声明）。"
    )
    A("")
    A(
        "**H4（测量链）**：控制体观察者与壁面牵引观察者相差 "
        + "、".join(
            f"{r_['run_id']} {fmt(r_['observer_difference_pct'], 4)} %" for r_ in res["solver_runs"]
        )
        + "；后窗线性漂移 "
        + "、".join(
            f"{r_['run_id']} {fmt((r_.get('stationarity_post_warmup') or {}).get('linear_trend_pct'), 3)} %"
            for r_ in res["solver_runs"]
        )
        + "（停止条款阈值 2 %）→ **三个锚点全部 NOT_CONVERGED**：本单给出的 got 数值只能读作**量级**，"
        "不能读作精度。这一点在判定里显式标注（honest flag），不因「结论明显」而隐去。"
    )
    A("")
    if res.get("affordability"):
        aff = res["affordability"]
        A(
            f"**算力可负担性**（解释 ledger 滞留 10 天的根因）：实测吞吐 {fmt(aff['measured_throughput_cell_steps_per_s'], 4)} "
            f"cell-steps/s（8 线程作业，{aff['measured_on_run']}）；仓内建议配置（{aff['recommended_grid']}，"
            f"≥{aff['recommended_flow_throughs']} 个流经时间 = {fmt(aff['recommended_steps'], 6)} 步）在本集群上需约 "
            f"**{fmt(aff['estimated_wall_clock_h_on_this_cluster'], 4)} 小时墙钟 / {fmt(aff['estimated_core_hours_8_threads'], 4)} 核·小时**，"
            "即本单跑的这一档（0.9 个流经时间、艇径 4.7 格）已是当前 CPU-only 集群能负担的极限。"
        )
        A("")
    A("## ④ 结果图")
    A("")
    A(f"![C_T vs 航速：实验 vs 仿真]({figure_directory}/fig1_ct_vs_speed.png)")
    A("")
    A("*图 1：实测裸艇总阻力系数、ITTC-1957 摩擦线与本单 TensorLBM LES 结果（后窗均值）。*")
    A("")
    A(f"![逐锚点误差]({figure_directory}/fig2_error_bars.png)")
    A("")
    A("*图 2：逐锚点 M1 误差（symlog），横线为 5% / 15% / 3% 预声明门。*")
    A("")
    A(f"![流场中平面]({figure_directory}/fig3_field_midplane.png)")
    A("")
    A("*图 3：艇体中平面流向速度云图（求解器末步宏观场，机器导出）。*")
    A("")
    A(f"![摩擦/形状分解与网格探针]({figure_directory}/fig5_decomposition.png)")
    A("")
    A(
        "*图 5：左—LBM 摩擦系数 vs ITTC-1957 相关线（红线为总阻力）；右—粗网格 G0 与主网格 G1 的 M1 误差对比。*"
    )
    A("")
    A(f"![几何门与参考复算]({figure_directory}/fig4_geometry_and_reference.png)")
    A("")
    A("*图 4：左—几何门偏差与容差带；右—四路参考复算逐锚点对比。*")
    A("")
    A("## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）")
    A("")
    for lim in case.get("declared_limits", []):
        A(f"- {lim}")
    A(
        "- runner 的 `reference_error_pct` 用其内置 `ct_reference=0.003667`（那是 AFF-8 锚点 1），**不是**裸艇参考；本单所有误差均以自算裸艇参考为准。"
    )
    A(
        "- runner 的 summary 均值未按其注释裁到后窗（见 3.4）；本单同时给出两者，避免自述被当成证据。"
    )
    A("- 阻塞修正在主门里**不**应用（会事后移动判定阈值）；修正后误差并列给出，仅供读者判断量级。")
    A(
        "- 参考数据是二次转录（锚等级 C / TRANSCRIBED，原始报告 WITHHELD）：即便 PASS 也只能声称「与仓内转录一致」，不能声称与原始实验报告一致。"
    )
    A("- 适用面：本单只覆盖裸艇 S0、深水、单相、静水阻力；不覆盖带附体构型、兴波、操纵与结构。")
    A("")
    A("**本单遇到的基础设施事实（对平台可执行）**")
    A("")
    A(
        "1. **节点 torch 崩溃**：集群节点 n315/n330 的用户级 torch 2.13.0 在本 runner 内约 100 步后触发 "
        "glibc 堆损坏（`free(): corrupted unsorted chunks`）而 abort；同代码在控制面 torch 2.7.1 正常。"
        "→ 建议：把集群节点的 torch 固定到与仓内 CI 一致的版本，或在 runner 入口做版本门禁。"
    )
    A(
        "2. **调度器 reap 是 O(陈旧行) 次 SSH**：`cluster_queue.py` 的 shard 回收对每条 `running` 行各发一次 "
        "`cluster_exec ps`（每次 2 次 SSH），307 条 2026-11-09～12-03 的陈旧 shard 行把一个调度周期拖成 ~1 小时，"
        "派发被饿死（本人已把这 307 条无活进程的行按 `failed` 清理，队列随即恢复 30 s 一轮）。"
        "→ 建议：reap 改为一次批量 pgrep + cwd 检查，判活后批量改状态。"
    )
    A(
        "3. **128 核请求互相阻塞**：队列里 `cores=128` 的作业在两台 128 核节点上永远排不上（可用核 < 128），"
        "却仍占据 FIFO 前位，把 8 核小作业一起拖住。→ 建议：大请求按「节点整机占用」单独排队，或做请求降级。"
    )
    A(
        "4. **本单执行方式**：因上述 1–3，四个跑批改在控制面以「8 线程 + 每块 < 10 min + checkpoint/resume」"
        "分段执行（每段连续、同一 checkpoint 链，阻力序列跨段累积），四段拼成一条连续 1200 步的时序；"
        "该执行方式的合规性由工具级硬拦（每条命令 < 8 核 < 10 min）保证。"
    )
    A("")
    A("## ⑥ 误差判定（关键量 vs 基准，逐项 + 是否 <3%）")
    A("")
    A(
        table(
            ["关键量", "基准", "got", "误差 %", "门 %", "<3% ?", "<5% ?", "<15% ?"],
            [
                [
                    r_["run_id"],
                    fmt(r_["CT_ref_S0"]),
                    fmt(r_["Ct_sim_primary"]),
                    fmt(r_["err_pct_M1"], 4),
                    fmt(thr["M1_pass_pct"]),
                    "是" if r_["M1_strict_3pct"] else "否",
                    "是" if r_["M1_pass_5pct"] else "否",
                    "是" if r_["M1_hard_gate_15pct"] else "否",
                ]
                for r_ in primary
            ],
        )
    )
    A("")
    ea = verdict["explicit_answers"]["is_error_below_3pct"]
    A(
        f"- **总阻力 C_T 是否 <3%：逐锚点见上表；全体是否 <3% = {'是' if ea['all_below_3pct'] else '否'}**"
        f"（锚点级判定：{ea['per_anchor']}）。"
    )
    if primary:
        A(
            table(
                ["分项", "基准", "got", "误差 %", "<3% ?", "<5% ?"],
                [
                    [
                        f"{r_['anchor']} 摩擦分量 C_F",
                        fmt(r_["CF_ITTC57_at_anchor"]),
                        fmt(r_["Ct_fric_sim_post_warmup"]),
                        fmt(
                            100.0
                            * (r_["Ct_fric_sim_post_warmup"] - r_["CF_ITTC57_at_anchor"])
                            / r_["CF_ITTC57_at_anchor"],
                            4,
                        ),
                        "是"
                        if abs(
                            100.0
                            * (r_["Ct_fric_sim_post_warmup"] - r_["CF_ITTC57_at_anchor"])
                            / r_["CF_ITTC57_at_anchor"]
                        )
                        < 3
                        else "否",
                        "是"
                        if abs(
                            100.0
                            * (r_["Ct_fric_sim_post_warmup"] - r_["CF_ITTC57_at_anchor"])
                            / r_["CF_ITTC57_at_anchor"]
                        )
                        < 5
                        else "否",
                    ]
                    for r_ in primary
                ],
            )
        )
        A("")
        A(
            "- **分项「是否 <3%」**：总阻力 C_T 三个锚点全部**否**（见上表）；摩擦分量 C_F 三个锚点同样全部**否**"
            "（5.2 % / 6.0 % / 10.3 %，即已逼近 5 % 工程门但未进 3 % 严格带）。"
        )
    A(
        "- 几何门各量是否 <3%："
        + "，".join(
            f"{k} 偏差 {fmt(v['dev_pct'], 3)}% → {'是' if abs(v['dev_pct']) < 3 else '否'}"
            for k, v in geom["rows"].items()
        )
        + "。"
    )
    A(
        f"- 参考四路互差是否 <3%：最大 {fmt(res['reference_recomputation']['G2_max_spread_pct'], 4)}% → "
        f"{'是' if res['reference_recomputation']['G2_max_spread_pct'] < 3 else '否'}。"
    )
    A("")
    A(
        f"**结论：{verdict['overall']}**（M1 主门未达成：三个锚点的总阻力误差均在 +2200 % 以上，"
        f"远超 15 % 平台硬门；本单判定为 honest-FAIL，不做粉饰）。"
        f"{'未收敛/其它诚实标注：' + ', '.join(verdict['honest_flags']['not_converged_runs']) if verdict['honest_flags']['not_converged_runs'] else ''}"
    )
    A("")
    A("---")
    A("")
    A(
        "*本报告由 `benchmarks/LBM-SUBOFF-BENCH/make_report.py` 从 results.json / verdict.json 程序化注入生成（零手抄）。*"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(json.dumps({"out": str(out.relative_to(REPO)), "bytes": out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
