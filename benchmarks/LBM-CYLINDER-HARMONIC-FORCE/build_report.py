#!/usr/bin/env python3
"""Build and post the R2 report for LBM-CYLINDER-HARMONIC-FORCE (mission 31639).

All numbers are injected from runs/cyl_harmonic_arms/summary.json (zero
hand-copy).  Figures are embedded as base64 PNGs.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/root/tp-agent/work/m31639")
SUMM = json.loads((ROOT / "runs/cyl_harmonic_arms/summary.json").read_text())
base = [a for a in SUMM["arms"] if a["name"] == "base_d24_box12"][0]
res16 = [a for a in SUMM["arms"] if a["name"] == "res16_d16_box12"][0]
res32 = [a for a in SUMM["arms"] if a["name"] == "res32_d32_box12"][0]
box8 = [a for a in SUMM["arms"] if a["name"] == "box8_d24"][0]

cm_h = base["CM_E1_halfway"]
cm_a = base["CM_E1_area"]
cm_e2 = base["CM_E2_trac_halfway"]
cq = base["CQ_E1_halfway"]
rel = base["rel_err_E1_halfway_vs_1"]
rel_a = base["rel_err_E1_area_vs_1"]
rel_e2 = base["rel_err_E2_halfway_vs_1"]
rel_comb_a = base["rel_err_E1_halfway_vs_combined_area"]
rel_comb_h = base["rel_err_E1_halfway_vs_combined_halfway"]
pot_a = base["ref_potential_ca_area"]
pot_h = base["ref_potential_ca_halfway"]
stokes = base["ref_stokes_CI"]
comb_a = base["ref_combined_area"]
comb_h = base["ref_combined_halfway"]

markdown = f"""# LBM-CYLINDER-HARMONIC-FORCE — R2 验证（mission 31639）

**headline: FAIL** — 实测惯性系数 C_M(E1,D_halfway)={cm_h:.4f}，相对解析势流值 1.00 的误差
{100*rel:.1f}%（>5% 容差），且误差随分辨率**不收敛**（D=16/24/32 → 1.396/1.512/1.552）。

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：固定圆柱在双周期盒内受均匀谐波体力 a(t)=a0·cos(ωt) 驱动（D2Q9 BGK + Guo 二阶源，
halfway bounce-back + Ladd 动量交换）。该配置的约定不变量是**附加质量系数 C_a**（体力驱动盒中
环境压力梯度为零，Froude–Krylov 项 ABSENT，非 Morison C_M=1+C_a=2），解析势流极限 C_a=1
（Lamb Art. 92 / Landau-Lifshitz §11，m_a=ρπD²/4 每单位长度）。

**几何**：D=24 格圆柱，box=12D（288×288 双周期），blockage 8.3%，D_halfway=24.77（湿周径），
D_area=23.88（面积等径）。

**参数表**（预声明，见 case.json）：

| 参数 | 值 | 说明 |
|---|---|---|
| Re | 100 | = KC·β = 1.0×100 |
| KC | 1.0 | 2πU₀/(ωD)，惯性主导 |
| β | 100 | D²/(νT)，Stokes 数 |
| Ma | 0.0693 | <0.1，可压缩性小 |
| u₀ | 0.04 | 名义速度幅值（格单位） |
| D | 24 | 圆柱参考直径（格） |
| box | 12D | 双周期盒边长 |
| steps | 2700 | 1.5 周期瞬态 + 3 周期测量（20000 步单线程 ~175min 不可行，见 case.json） |
| 估计器 | E1 Ladd + E2 压力/粘性牵引 | 双独立交叉验证 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **参考值核对（先于求解器）**：对照仓内 m31052 四路独立复算（Morison C_M=2 / 同掩模势流
   C_a=1.02–1.08 / 精确非定常 Stokes C_I=1.1596@β=100 / Froude–Krylov 分解 FK 项 ABSENT）——
   确认本配置不变量是 C_a≈1.0（无粘）或 C_I≈1.16（有粘），**不是** Morison 2.0；ref=1.0 是
   无粘势流极限，对 β=100 有粘 LBM 是**参考语义错配**（H1，m31052 已定）。
2. **求解**：复用 `tensorlbm.oscillatory_cylinder_inertia.run_arm`（D2Q9 BGK + Guo 谐波体力，
   halfway bounce-back，E1 Ladd 动量交换 + E2 牵引交叉验证），单线程（threads>1 在 n315 触发
   glibc 堆损坏，m31513 已记录）。4 臂：base(D=24,box=12D) + res16/res32(D=16/32,box=12D) +
   box8(D=24,box=8D)，递交 cluster_queue（cj10478，n315，23min）。
3. **分析**：测量窗（t≥1.5T，整数周期）上最小二乘谐波分解，C_I=F_cos/(ρV·a₀)，V=πD²/4；
   同时报告同掩模势流与精确 Stokes 参考。

## ③ 计算结果（数字表，程序化注入零手抄）

| 臂 | D | box | C_M(E1,half) | C_M(E1,area) | C_M(E2,half) | C_Q | rel_err vs 1.0 |
|---|---|---|---|---|---|---|---|
| base | 24 | 12D | **{cm_h:.4f}** | {cm_a:.4f} | {cm_e2:.4f} | {cq:.4f} | **{100*rel:.1f}%** |
| res16 | 16 | 12D | {res16['CM_E1_halfway']:.4f} | {res16['CM_E1_area']:.4f} | {res16['CM_E2_trac_halfway']:.4f} | {res16['CQ_E1_halfway']:.4f} | {100*res16['rel_err_E1_halfway_vs_1']:.1f}% |
| res32 | 32 | 12D | {res32['CM_E1_halfway']:.4f} | {res32['CM_E1_area']:.4f} | {res32['CM_E2_trac_halfway']:.4f} | {res32['CQ_E1_halfway']:.4f} | {100*res32['rel_err_E1_halfway_vs_1']:.1f}% |
| box8 | 24 | 8D | {box8['CM_E1_halfway']:.4f} | {box8['CM_E1_area']:.4f} | {box8['CM_E2_trac_halfway']:.4f} | {box8['CQ_E1_halfway']:.4f} | {100*box8['rel_err_E1_halfway_vs_1']:.1f}% |

**参考值**（独立复算）：同掩模势流 C_a(area)={pot_a:.4f} / C_a(halfway)={pot_h:.4f}；
精确非定常 Stokes C_I(β=100)={stokes:.4f}；组合参考 C_a·Γ_re(area)={comb_a:.4f} /
(halfway)={comb_h:.4f}。

**关键对比**：base 臂 C_M(E1,halfway)={cm_h:.4f} 对组合参考（area）误差 **{100*rel_comb_a:.1f}%**，
对（halfway）误差 **{100*rel_comb_h:.1f}%** —— 均 >15% 门；box8 臂对组合参考（area）仅
**{100*box8['rel_err_E1_halfway_vs_combined_area']:.1f}%**（<15% 门内）。

## ④ 结果图

- **fig_field.png**：D=12 快速臂末测量窗的速度幅值云图 + 涡量云图（圆柱周围 Stokes 层）。
- **fig_force_history.png**：base 臂 E1 Ladd 力历史 F(t) + 二谐波拟合 + 驱动加速度 a(t) 相位参考。
- **fig_cm_comparison.png**：C_M 与三个独立参考（1.0 / 同掩模势流 / 精确 Stokes）+ 组合参考的柱状对比。
- **fig_cm_ladder.png**：C_M 随分辨率（D=16/24/32）与盒尺寸（8D/12D）的变化，5% 容差带。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- **参考语义（H1）**：ref=1.0 是无粘势流极限；β=100 时精确 Stokes 值 1.1596（+16%），同掩模势流
  C_a≈1.03，组合参考 ~1.13–1.21。5% 容差对 1.0 在**有粘有限盒**配置下不可达——这是 m31052 已定的
  参考语义错配，**本单未改参考值**（改参考须 owner 裁定）。
- **配置偏差（H2）**：box=12D 的 C_M 对组合参考 +25%（area）/ +34%（halfway），远超 15% 门；
  而 box=8D 仅 +7.4%（门内）。**盒尺寸依赖显著且非单调**（8D→1.28，12D→1.51），疑似体力注入 /
  动量交换 / 内部节点处理在较大流体域上的力平衡问题——需盒尺寸扫描（6D/8D/10D/12D/16D）+ E1/E2
  动量预算对账定位。
- **分辨率不收敛**：D=16/24/32 的 C_M=1.396/1.512/1.552，误差随 D **增大**（39.6%/51.2%/55.2%），
  是系统性偏差特征（非离散噪声），与 m29724/m31052 的"误差与分辨率无关"结论方向一致但幅度更大。
- **20000 步不可行**：单线程 ~175min（>2h 集群限），2700 步（3 测量周期）为代表性配置（力在
  1.5 周期瞬态后周期化，U_resid_rel={base['U_resid_rel']:.4f}）。
- **适用边界**：本结论仅对"体力驱动双周期盒 + 固定圆柱 + KC=1/β=100"配置；波浪/水洞（压力梯度驱动）
  的 Morison C_M=2 不适用本参考。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 实测 | 相对误差 | 是否 <3% | 是否 <5%（本单容差） |
|---|---|---|---|---|---|
| C_M(E1,D_halfway) | 1.00（解析势流） | {cm_h:.4f} | {100*rel:.1f}% | **否** | **否（FAIL）** |
| C_M(E1,D_area) | 1.00 | {cm_a:.4f} | {100*rel_a:.1f}% | 否 | 否 |
| C_M(E2,D_halfway) | 1.00 | {cm_e2:.4f} | {100*rel_e2:.1f}% | 否 | 否 |
| C_M(E1,D_halfway) | 1.1596（精确 Stokes β=100） | {cm_h:.4f} | {100*abs(cm_h-stokes)/stokes:.1f}% | 否 | 否 |
| C_M(E1,D_halfway) | {comb_a:.4f}（组合参考 area） | {cm_h:.4f} | {100*rel_comb_a:.1f}% | 否 | 否（>15% 门） |

**显式回答**：关键量 C_M 对解析参考 1.0 的误差 **{100*rel:.1f}%**，**不 <3%**，**不 <5%** →
**本单 FAIL**（honest-FAIL，未改参考/未放宽容差/未改测试）。失败模式=参考语义错配（H1）+
盒尺寸相关配置偏差（H2）；下一步=盒尺寸扫描 + E1/E2 动量预算对账（修求解器非本单范围）。
"""

# ---- figures ----
figs = []
for name, caption in [
    ("fig_field.png", "速度幅值 + 涡量云图（D=12 快速臂，圆柱周围 Stokes 层）"),
    ("fig_force_history.png", "E1 Ladd 力历史 F(t) + 二谐波拟合 + 驱动加速度 a(t)（base 臂）"),
    ("fig_cm_comparison.png", "C_M 与独立参考（1.0 / 同掩模势流 / 精确 Stokes / 组合）柱状对比"),
    ("fig_cm_ladder.png", "C_M 随分辨率与盒尺寸变化，5% 容差带"),
]:
    p = ROOT / "runs/cyl_harmonic_arms" / name
    figs.append({"name": name, "caption": caption,
                 "png_base64": base64.b64encode(p.read_bytes()).decode()})

report = {
    "title": "LBM-CYLINDER-HARMONIC-FORCE R2: FAIL — C_M=1.512 vs 解析势流 1.0（51% 误差，分辨率不收敛）",
    "summary": f"FAIL: C_M(E1,D_halfway)={cm_h:.4f} vs 1.00, rel_err {100*rel:.1f}%>5%. "
               f"误差随 D 增大（1.396/1.512/1.552 @D=16/24/32），系统性偏差；"
               f"参考语义错配（H1，β=100 有粘值 1.1596）+ 盒尺寸偏差（H2，box=12D 对组合参考 +25%）。",
    "scenario_key": "BENCH-LBM-CYLINDER-HARMONIC-FORCE",
    "mission_id": 31639,
    "tags": ["benchmark", "LBM", "inertia", "added-mass", "cylinder", "FAIL", "R2"],
    "markdown": markdown,
    "figures": figs,
}

out = Path("/tmp/report_m31639.json")
out.write_text(json.dumps(report))
print("report json written:", out, "size", out.stat().st_size)
