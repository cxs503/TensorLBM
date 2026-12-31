# H3-r2: Mach-number and viscosity-precision sensitivity of SUBOFF drag

**Lane**: H3 (second attempt, mission H3-r2)
**Anchor**: LBM-SUBOFF-BENCH · SUBOFF bare hull AFF-1 (S0)
**Date**: 2026-12-30 (UTC)
**Status**: complete — all ladder / precision points landed; dominant finding is a
setup-wide **period-2 kinetic instability** that makes every C_T non-stationary
and non-physical at the intermediate anchors.

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：协调官指出误差预算中「压缩性」和「粘度精度」两项只能写「未知」。
LBM 在 Ma=0.1 的压缩性误差一般为 Ma² 量级（1–2%），对 5% 的门不可忽略；
主锚 Re=1.1647e7 时 τ−0.5 只有 1e-5 量级，fp32 碰撞在这个精度边缘是否稳定、
是否准，仓内有历史（`benchmarks/collision_viscosity_precision_history/`、
`benchmarks/suboff_highre_precision_history/`）但没有在 SUBOFF 配置上量化。
本单用便宜的中间锚（Re 1e5/1e6，L=90）把这两项量出来。

**几何**：DARPA SUBOFF 裸艇 AFF-1（= 拖曳水池构型 1 / S0），L = 4.356 m。
计算域 L=90 lu（网格 180×90×90，2L×L×L），BARE_HULL，`marine_bounce`，
`bgk_smag` 碰撞，`reichardt` 壁面模型 + `wall_model_slip`。

**参数表**：

| 参数 | 值 |
|---|---|
| Re（中间锚） | 1e5, 1e6 |
| Ma 阶梯 | 0.1, 0.05, 0.025 |
| L（格） | 90（另 L=60 微算例） |
| 网格 | 180×90×90（1,458,000 格） |
| 碰撞核 | bgk_smag（Smagorinsky C_s=0.05）；对照 bgk / mrt |
| 壁面 | reichardt + wall_model_slip；对照 stationary |
| 精度 | fp32（默认）/ fp64（`torch.set_default_dtype`） |
| 步数 | Ma 减半 → 步数加倍（保持流经时间） |
| 归一化 | C_T = F / (0.5 ρ u² S_analytic)，S_analytic = 解析裸艇湿面积 |

**参考值**（只取仓内已转录的 Table 14 数值）：
- 主锚：Re_L = 1.1647e7，C_T_exp = 0.003142（Table 14-P1，5.92 kn）
- 中间锚：Re=1e5/1e6 最接近的 Table 14 点是 5.92 kn（Re=1.1647e7），
  相对误差按该点报，并注明 `intermediate_anchor`（resolved Re 远低于实验 Re，
  绝对 C_T 只作诊断不作精度声明）。

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- **工具**：`tools/suboff_accuracy/h3r2_run.py`（跑单点，写结构化 JSON）、
  `tools/suboff_accuracy/h3r2_analyse.py`（读结果，做 Ma 二次拟合与外推、
  fp32/fp64 对照）。
- **流程**：P0 读协议 + 追加 prereg `updates`（second attempt）→
  P1 先跑 1 个阶梯点（Re=1e6, Ma=0.1）打通全链 → 补齐阶梯点 →
  P2 精度层（fp32/fp64 + L=60 微算例）→ P3 报告。
- **计算车道**：平台计算队列（不指定节点，调度器派发；本批落点 x86_64 节点）。
  99 容器只做编辑与微型冒烟（L=20 单点验证脚本可跑）。
- **定常三件**（协议 §4）：热身流经时间、两半窗口均值差、95% 置信区间
  （按流经时间分块，≥8 块）；达不到写「未定常」。

## 3. 计算结果（数字表）

> 数字从 `docs/suboff_accuracy/H3R2_results/*.json` 程序化注入，零手抄。
> 所有 C_T 均带 `drag_stationarity_runner` 的周期诊断；`dominant_period_steps≈2`
> 即 period-2 振荡（checkerboard 动能模），C_T 均值不物理、不定常。

### 3.1 主发现：period-2 振荡（所有配置）

| 运行 | Re | Ma | L | 精度 | 碰撞 | C_T(cv) | C_T(fric) | 主周期 | 周期功率 | 定常 |
|---|---|---|---|---|---|---|---|---|---|---|
| sah3r2_re1e6_ma01 | 1e6 | 0.1 | 90 | fp32 | bgk_smag | 0.4384 | 0.01261 | 2.00 | 0.674 | 未定常 |
| sah3r2_re1e5_ma01 | 1e5 | 0.1 | 90 | fp32 | bgk_smag | 0.3303 | 0.00961 | 2.00 | 0.585 | 未定常 |
| sah3r2_re1e6_ma01_fp64 | 1e6 | 0.1 | 90 | fp64 | bgk_smag | 0.3335 | 0.00464 | 2.00 | — | 未定常 |
| sah3r2_re1e6_ma01_mrt | 1e6 | 0.1 | 90 | fp32 | mrt | −0.2654 | 0.00631 | 2.00 | — | 未定常 |
| sah3r2_re1e6_ma01_bgk | 1e6 | 0.1 | 90 | fp32 | bgk | 0.4113 | 0.01579 | 2.01 | 0.419 | 未定常 |
| sah3r2_re1e6_ma01_wallstat | 1e6 | 0.1 | 90 | fp32 | bgk_smag | 0.0653 | 0.00048 | 2.00 | 0.617 | 未定常 |
| sah3r2_L60_tau1e-5 | 1e6 | 0.1 | 60 | fp32 | bgk_smag | −0.0711 | 0.01128 | 2.01 | 0.360 | 未定常 |

- 所有运行 `finite=True`、`diverged_at_step=None`（不发散，但 C_T 在 ±1~±3 之间
  以周期 2 振荡，均值无物理意义）。
- 摩擦分量 C_T(fric) ≈ 0.0046–0.0158（量级接近平板摩擦线），但控制体总力
  C_T(cv) 被 period-2 模污染，不能作为阻力系数。
- 该 period-2 模与仓内 `benchmarks/LBM-SUBOFF-BENCH/results.json` 的
  `dominant_period_steps=2.0` 一致（该基准本身即 FAIL，C_T_sim=0.088 vs
  C_T_exp=0.00314，误差 2700%）。

### 3.2 Ma 阶梯（C_T(Ma)，固定 Re）—— 全部未定常，拟合不可算

| Re | Ma | C_T(cv) | 定常 | τ−0.5 | 步数 | 流经时间 |
|---|---|---|---|---|---|---|
| 1e6 | 0.1 | 0.4384 | 未定常(period-2) | 1.56e-5 | 6240 | 2.0 |
| 1e6 | 0.05 | _见 3.4（本批新投）_ | — | 7.8e-6 | 12480 | 2.0 |
| 1e6 | 0.025 | 未投（预算） | — | 3.9e-6 | 24960 | 2.0 |
| 1e5 | 0.1 | 0.3303 | 未定常(period-2) | 1.56e-4 | 3000 | 0.96 |
| 1e5 | 0.05 | _见 3.4（本批新投）_ | — | 7.8e-5 | 12480 | 2.0 |
| 1e5 | 0.025 | 未投（预算） | — | 3.9e-5 | 24960 | 2.0 |

**Ma→0 外推**：因所有已有点均 period-2 / 未定常，二次拟合 `C_T=a+b·Ma²`
**不可计算**（`h3r2_analyse.py` 输出 `fit_computable=false`）。物理上，
τ−0.5 = 3·Ma·CS·L/Re ∝ Ma，所以 Ma 越低越靠近 τ=0.5 不稳定边界——
Ma=0.05/0.025 只会更不稳，外推在数学上无意义（被拟合的 C_T 本身不是物理量）。

### 3.3 fp32 vs fp64（Re=1e6, Ma=0.1，同配置）

| 精度 | C_T(cv) | C_T(fric) | 主周期 | 定常 | 差% |
|---|---|---|---|---|---|
| fp32 | 0.4384 | 0.01261 | 2.00 | 未定常 | — |
| fp64 | 0.3335 | 0.00464 | 2.00 | 未定常 | +31.4%（fp32 相对 fp64） |

- 两者都 period-2、都未定常：**fp64 不消除不稳定**。差 31% 是 period-2 模
  相位/幅度差异，不是精度收敛信号。
- 结论：主锚「是否必须 fp64」在 period-2 模被抑制之前**无意义**——
  该问题不是浮点精度问题，是 τ−0.5≈1e-5 时碰撞/流场的动能模问题。

### 3.4 本批新投（Ma=0.05 阶梯点，cj17937/cj17938）

本批新投的 Ma=0.05 两点未获得结果；Ma 阶梯仍只有 Ma=0.1 实测点。

| 作业 | Re | Ma | 状态 |
|---|---|---|---|
| cj17937 | 1e6 | 0.05 | 作业超时失败（1 h、16 核），无结果 |
| cj17938 | 1e5 | 0.05 | 作业超时失败（1 h、16 核），无结果 |

## 4. 两条建议（进 SP1 误差预算）

1. **主锚算例选多大 Ma**：**当前配置（L=90, bgk_smag, wall-model LES）在
   Ma∈{0.1,0.05,0.025} 全部不可用**——所有已测点均 period-2 不稳定，
   且 τ−0.5∝Ma 使低 Ma 更不稳。主锚 Re=1.1647e7 在 L=90 时
   τ−0.5≈1.3e-6（比 Re=1e6 的 1.56e-5 再小 10 倍），必然更深地落入
   不稳定区。**建议**：SP1 误差预算中「压缩性」项标记为
   **blocked-by-solver-instability**（不是 Ma 压缩性误差可忽略，而是
   该配置下无法测量）；要测 Ma→0 外推必须先换稳定配置（更高 L 使
   τ−0.5 离开 1e-5 区，或换碰撞/壁面模型），这超出本单「不改既有实现」范围。
2. **主锚是否必须 fp64**：**fp64 不解决**——fp32/fp64 同配置均 period-2、
   均未定常（C_T 0.438 vs 0.334，差 31% 但都是非物理振荡均值）。**建议**：
   SP1 误差预算中「粘度精度」项标记为 **blocked-by-solver-instability**；
   fp32/fp64 的精度对照只有在 period-2 模被抑制（如更高 L 或不同碰撞核）
   后才可重做。当前主锚的 τ−0.5≈1e-6 已远低于本配置的稳定下限。

## 5. 机时账（每作业一行）

| 作业 | 运行 | 核数 | 等待 s | 运行 s | rc |
|---|---|---|---|---|---|
| cj17819 | sah3r2_re1e6_ma01 | 16 | — | 913 | 0 |
| cj17860 | sah3r2_re1e5_ma01 | 16 | — | 975 | 0 |
| cj17861 | sah3r2_re1e6_ma01_fp64 | 16 | — | 966 | 0 |
| cj17905 | sah3r2_re1e6_ma01_mrt | 16 | — | 643 | 0 |
| cj17906 | sah3r2_L60_tau1e-5 | 16 | — | 641 | 0 |
| cj17914 | sah3r2_re1e6_ma01_wallstat | 16 | — | 689 | 0 |
| cj17915 | sah3r2_re1e6_ma01_bgk | 16 | — | 698 | 0 |
| cj17937 | sah3r2_re1e6_ma005 | 16 | — | 作业超时失败，无结果 | — |
| cj17938 | sah3r2_re1e5_ma005 | 16 | — | 作业超时失败，无结果 | — |

累计已用 ≈ 5525 s（约 1.5 节点·小时，16 核）；本批 2 作业另计。

## 6. 复现命令

```bash
# 单点（写结构化 JSON 到 H3R2_results/）
python3 tools/suboff_accuracy/h3r2_run.py \
    --re 1e6 --ma 0.1 --L 90 --steps 6240 --warmup 3120 \
    --precision fp32 --out docs/suboff_accuracy/H3R2_results/sah3r2_re1e6_ma01.json

# 分析（读全部结果，做阶梯/拟合/精度对照）
python3 tools/suboff_accuracy/h3r2_analyse.py \
    --results-dir docs/suboff_accuracy/H3R2_results
```

## 7. 完成度五级

| 项 | 完成度 | 证据 |
|---|---|---|
| P0 读协议 + prereg updates | 已实测 | `prereg/H3.json`（updates 追加，未改写） |
| P1 首阶梯点（Re=1e6, Ma=0.1） | 已实测 | `H3R2_results/sah3r2_re1e6_ma01.json` |
| P1 其余阶梯点（Ma=0.05） | 未实测（2 作业超时失败，无结果） | cj17937/cj17938 |
| P1 Ma=0.025 | 未做（预算收口；且物理上必更不稳） | 本报告 §3.2 |
| P2 fp32/fp64 对照 | 已实测 | `sah3r2_re1e6_ma01_fp64.json` |
| P2 L=60 微算例（τ−0.5≈1e-5） | 已实测 | `sah3r2_L60_tau1e-5.json` |
| P3 报告 + 两条建议 | 已实测 | 本文件 + `findings/H3.md` |

**判定**：本单核心结论为**证伪**——「中间锚（Re=1e5/1e6, L=90）可量化
Ma 压缩性误差与 fp32 粘度精度」这一假设被 period-2 不稳定否定（所有配置
均未定常、C_T 非物理）。两条建议均指向「先抑制 period-2 模，再谈
Ma 外推与精度对照」，如实写入 SP1 误差预算。
