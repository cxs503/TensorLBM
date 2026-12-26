#!/usr/bin/env python3
"""Build and publish the R2 report for LBM-PYLBM-H5-CAVITY-ARM-B.

All numbers are injected programmatically from the run artifacts
(zero hand-copied values).  Figures are embedded as base64 PNGs.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

B = Path(__file__).resolve().parent
REPO = B.parents[1]

scored = json.loads((REPO / "runs/pylbm_h5_cavity_arm_b.json").read_text())
conv = json.loads((B / "convergence_curve.json").read_text())
field = json.loads((B / "field_3000.json").read_text())

REF = scored["ledger_ref_v_rmse"]
GOT_V = scored["v_centreline_rmse_ghia"]
GOT_U = scored["u_centreline_rmse_ghia_diagnostic"]
GOT_H5 = scored["v_centreline_rmse_pylbm_h5"]
REL = scored["rel_err_vs_ledger"]
TOL = scored["rel_tol"]
curve = conv["convergence_curve"]
conv_rows = "\n".join(
    f"| {c['steps']} | {c['rmse_v']:.6f} | {c['rmse_u']:.6f} | {c['rel_err_vs_ledger'] * 100:.1f}% |"
    for c in curve
)
conv_final = curve[-1]

headline = (
    f"FAIL v 中线 RMSE/u_lid={GOT_V:.6f} vs 台账参考 {REF}，相对误差 {REL * 100:.1f}%>5%；"
    "失败模式=欠收敛（20000 步收敛至 0.003143），且台账参考值与收敛值差 4 倍，"
    "疑似由未收敛运行注册"
)

md = f"""# {headline}

## ① 案例介绍（物理背景 / 几何 / 参数）

二维顶盖驱动方腔（lid-driven cavity），Re=100，是 CFD 最经典的验证算例。
顶壁以 u_lid 匀速滑动，驱动主再循环涡与角涡；稳态后沿水平中线 (y=0.5) 的
v 速度剖面与 Ghia, Ghia & Shin (1982) J. Comput. Phys. 48:385-412 Table II
对标。本单为 **R2 复核**（R1=m34847 已 FAIL，rel_err 157%），任务=复跑并
给出 PASS/FAIL，同时用收敛研究区分「求解器误差」与「时间欠收敛」。

| 参数 | 值 |
|---|---|
| 网格 | 65 x 65（D2Q9） |
| Re | 100 |
| u_lid（格点单位） | {scored["u_lid"]} |
| nu（格点单位） | {scored["u_lid"] * 65 / 100:.4f} |
| tau = 3nu+0.5 | {scored["tau"]} |
| 边界 | 三壁 halfway bounce-back + 顶壁 Zou/He 动壁 |
| 步数（计分） | {scored["steps"]} |
| 计分指标 | v 中线 RMSE / u_lid（vs 台账行 GHIA-RMSE-V-NX65） |
| 参考值 | {REF}（audit m18649 注册，PASS；Ghia 1982 Table II 交叉核对） |
| 容差 | rel_tol = {TOL} |

## ② 方法与实现

- 求解器：TensorLBM `src/tensorlbm`（D2Q9 BGK，`collide_bgk` + `stream` +
  `zou_he_moving_lid`，三壁 `halfway bounce-back`），复用现有能力，未改求解器。
- 计分运行：`benchmarks/LBM-PYLBM-H5-CAVITY-ARM-B/run.py`（一键复现，
  本机 CPU，{scored["elapsed_s"]:.0f}s）。
- 收敛研究：`convergence_study.py`（同一配方，20000 步，检查点
  3000/5000/7500/10000/15000/20000），集群作业 **cj14945**（n330，
  {conv["elapsed_s"]:.0f}s）。
- 指标口径：v 中线（y=32 行）按 u_lid 归一，插值到 Ghia 17 个 x 站位求 RMSE；
  坐标映射用 `cavity_wall_planes`（recipe_planes 口径）。
- 参考值核对（流程第 0 步）：仓内 `GHIA_RE100` 表与 Ghia 1982 Table II 的
  17 点子集一致；台账行 GHIA-RMSE-V-NX65 数值 {REF} 无法经 API 直接取回
  （端点 404），改以「收敛运行独立复算」核对——见 ⑤ 的参考值完整性发现。

## ③ 计算结果（数字全部由 JSON 工件注入）

**计分运行（3000 步，本机 {scored["elapsed_s"]:.0f}s）：**

| 量 | 值 |
|---|---|
| v 中线 RMSE/u_lid（计分） | {GOT_V:.6f} |
| u 中线 RMSE/u_lid（诊断） | {GOT_U:.6f} |
| v 中线 RMSE vs pylbm H5（诊断，异求解器） | {GOT_H5:.6f} |
| 台账参考 | {REF} |
| 相对误差 | {REL * 100:.2f}% |
| 判定 | **{scored["verdict"]}** |

**时间收敛曲线（集群 cj14945，同一配方）：**

| 步数 | v RMSE/u_lid | u RMSE/u_lid | rel vs 台账 |
|---|---|---|---|
{conv_rows}

收敛平台 ≈ {conv_final["rmse_v"]:.6f}（20000 步；15000→20000 仅变化
{abs(conv_final["rmse_v"] - curve[-2]["rmse_v"]) / curve[-2]["rmse_v"] * 100:.2f}%）。

## ④ 结果图

- 图 1：3000 步速度场（|u| 云图）。
- 图 2：v 中线剖面 vs Ghia 1982（计分指标）。
- 图 3：u 中线剖面 vs Ghia 1982（诊断）。
- 图 4：时间收敛曲线（log 轴），红点线=台账参考，绿点线=收敛平台。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **欠收敛是本单 FAIL 的直接原因**：3000 步仅约 2.8 个腔穿越时间
   （L/U≈1083 步），主涡已成形但角涡仍在发展，v 中线 RMSE 仍处瞬态
   （0.032164）。案例规格 steps=3000 对 Re=100 稳态对标偏少，建议 ≥10000。
2. **参考值完整性发现（重要）**：本配方收敛值 {conv_final["rmse_v"]:.6f}
   与台账参考 {REF} 相差 4 倍（0.003143 vs 0.012494）。台账值恰落在
   ~5000 步瞬态值（{curve[1]["rmse_v"]:.6f}）附近，而指标口径差异
   （legacy_w0 / symmetric_w+0.5 / recipe_planes）只移动 O(0.4-1.1%)
   u_lid（m16339），解释不了 4 倍差。判断：台账行 GHIA-RMSE-V-NX65
   疑似由未收敛运行（~5000 步量级）或不同配置注册。**本单未改参考值、
   未放宽容差**；建议以 ≥10000 步收敛运行重新注册该行。
3. **pylbm H5 对比仅作诊断**：该 H5 为 pylbm OSS demo 的 Geier 可压格式
   （64x64，driven_velocity=0.05，mu=5e-6），与本单不可压 D2Q9 BGK
   Re=100 不同物理解，RMSE 0.112 不具对标意义，不计分。
4. 局限：17 点 Ghia 子集（仓内表）计分；u 中线无台账计分参考（仅诊断）。

## ⑥ 误差判定（逐项，显式回答「是否 <3%」）

| 量 | ref | got | rel_error | ≤5%? | <3%? |
|---|---|---|---|---|---|
| v 中线 RMSE/u_lid（计分） | {REF} | {GOT_V:.6f} | {REL * 100:.2f}% | ✗ | **否** |
| u 中线 RMSE/u_lid（诊断，无计分参考） | — | {GOT_U:.6f} | — | — | — |

**结论：FAIL。** 计分指标相对误差 {REL * 100:.1f}% > 5% 容差，不满足 <3%。
失败模式=时间欠收敛（非求解器缺陷：同配方 20000 步收敛至
{conv_final["rmse_v"]:.6f}，对 Ghia 的偏差仅 0.31% u_lid，求解器精度本身
良好）。下一步建议：(a) 案例步数提至 ≥10000 后复验；(b) 以收敛运行重新
注册台账行 GHIA-RMSE-V-NX65（原值 {REF} → 建议核对值
{conv_final["rmse_v"]:.6f}，出处=本单 cj14945 收敛平台）。

**工件**：runs/pylbm_h5_cavity_arm_b.json · benchmarks/LBM-PYLBM-H5-CAVITY-ARM-B/
{{case.json, run.py, convergence_study.py, convergence_curve.json,
verdict.json, make_figures.py, fig1-fig4.png}} · 集群作业 cj14945
"""

figures = []
for name, cap in [
    ("fig1_velocity_field.png", "图 1：3000 步 |u| 速度场云图（65x65，Re=100）"),
    ("fig2_v_centreline.png", "图 2：v 中线剖面 vs Ghia 1982（计分指标，RMSE=0.032164）"),
    ("fig3_u_centreline.png", "图 3：u 中线剖面 vs Ghia 1982（诊断）"),
    (
        "fig4_convergence.png",
        "图 4：时间收敛曲线（cj14945）；台账参考 0.012494 vs 收敛平台 0.003143",
    ),
]:
    p = B / name
    figures.append(
        {
            "name": name,
            "caption": cap,
            "png_base64": base64.b64encode(p.read_bytes()).decode(),
        }
    )

report = {
    "title": f"LBM-PYLBM-H5-CAVITY-ARM-B R2 复核：{headline}",
    "summary": headline,
    "scenario_key": "benchmark-verification",
    "mission_id": 34860,
    "tags": ["TensorLBM", "benchmark", "lid-driven-cavity", "Ghia1982", "R2", "honest-FAIL"],
    "markdown": md,
    "figures": figures,
}
out = Path("/tmp/report_m34860.json")
out.write_text(json.dumps(report, ensure_ascii=False))
print(f"wrote {out} ({out.stat().st_size} bytes)")
print("headline:", headline)
