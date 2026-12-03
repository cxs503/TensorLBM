# 交差审计 m21929 — R5 自由能选择臂（XVAL-LBM-R4-COEXISTENCE-CALIBRATION-AND-FREE-ENER）

审计席 m29208（board-audit）。对象：m21929（TensorLBM，succeeded，PR #2511 merged，报告 id 19777）。
结论先行：**判级 L3（系统集成），verdict 已落表 tensor_maturity_verdicts id=1005**。核心决策可复现，
但基准裁判 0 行 + 1 个稳健臂不可复现，L4 不成立。

## 1 案例介绍（物理背景/几何/参数）

m21929 补齐 MCMP 分层 Poiseuille 战役 R4 反证之后的「自由能选择臂」：R4 已判定赝势（Shan–Chen 类）
模型不满足准则③（壁面体相运动，S_ifc=8.6e-3），m21929 用**同一度量**实测自由能二元模型臂并做头对头选择。

| 量 | 值 | 备注 |
|---|---|---|
| 自由能 | f = A(−φ²/2+φ⁴/4)+κ\|∇φ\|²/2 | A=0.1 |
| κ（standard / matched） | 0.2 / 0.223456 | ξ=2 / ξ=1.676（matched 臂 w_10_90=4.645 格 = R4 共存标定 Shan–Chen 宽度） |
| τ_f, τ_φ, Γ | 1.0, 2.0, 0.05 | M=0.025 |
| 域 | 64×4（ny128 臂 128×4），band=32 | 全周期，无壁无驱动 |
| 步数 | 20000（稳健臂 8000） | float64 主臂 + float32 臂 |
| 解析锚 | w_10_90=2·atanh(0.8)·ξ；σ=(2/3)√(2κA) | 仅用于比较 |

## 2 怎么做的（审计流程）

1. **取证**：GET /tensor/missions/21929（result/pr_gate/evidence）+ GET /tensor/reports/19777（六段齐全：
   案例/方法/结果/图/局限/误差判定+复现）。
2. **基准裁判**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-R4-COEXISTENCE-CALIBRATION-AND-FREE-ENER'`
   → **0 行**。该锚点无登记基准案例；报告中的「基准」=解析锚（模型内部一致性）+已提交的 R4 赝势对照
   （benchmarks/verified/mcmp_stratified_poiseuille/result_r4_probe.json，main 中存在）。
3. **repro_cmd 独立复跑**（fresh checkout，m29208 工作树）：按 docs §7 命令重生成 6 个 run JSON
   （static_interface.py ×6，~3 min 本机短算），再跑 selection.py 重生成 selection.json/table.md/图。
4. **测试复跑**：pytest tests/test_free_energy_selection_static_interface.py。
5. **判级+落表**：tensor_maturity_verdicts（board-audit）。

## 3 计算结果（程序化注入，零手抄）

**复现对照（报告 19777 表 vs 审计复跑 table.md）**：

| run | 报告 S_ifc | 复跑 S_ifc | 判定 |
|---|---|---|---|
| matched f64 | 1.241e-09 | 1.241e-09 | 精确复现 |
| matched_f32 | 9.668e-07 | 9.668e-07 | 精确复现 |
| matched_gamma050_f32 | 1.564e-07 | 1.564e-07 | 精确复现 |
| matched_ny128_f32 | 8.725e-06 | **1.505e-04** | **不可复现（17.3×；decay +0.186→−0.112 dec/1k）** |
| standard f64 | 1.262e-09 | 1.262e-09 | 精确复现 |
| standard_f32 | 3.018e-07 | 3.018e-07 | 精确复现 |

w_10_90/σ 六臂全部复现（4.731/4.731/4.731/4.732/4.430/4.430 格；σ 0.13580/0.13579/0.13581/0.13578/0.12792/0.12791）。
复跑 selection.py：**selection=free-energy，D1/D2/D3/D4 全 P**（与报告一致）。
ny128 臂用 8000 与 20000 步、文档参数均复现不出 8.725e-06（20000 步得 9.51e-05），归因=原始工件未入库、
代码/参数漂移，无法从现有证据闭合；**不影响 D1–D4 与最终选择**（该臂为稳健性检查，非主证据）。

**测试**：6 passed（5.98s，审计复跑；工件缺席时 5 passed+1 skipped，skipif 为设计行为）。

## 4 结果图

下图为审计复跑 selection.py 重新生成的三面板图（与 m21929 原图同管线）：

![r5_free_energy_selection](r5_free_energy_selection.png)

## 5 注意点 / 局限

- **基准裁判 0 行**：锚点无 tensor_benchmark_cases 登记案例，「基准判据」无法机器裁定；报告的比较对象是
  解析锚（模型内部一致性）+已提交 R4 对照，属合法但非外部基准。建议后续把 R5 选择判据（D1–D4 阈值）
  登记进 tensor_benchmark_cases 以闭合裁判链。
- **ny128 稳健臂不可复现**（17.3× S_ifc）：原始 artifacts 未提交（artifacts/ 不上 GitHub），复现链依赖
  文档命令；该臂数值在报告表中已失真，但决策不变。
- **路径迁移**：cases/free_energy_selection/ 已被 commit 588441e63 迁至 benchmarks/pending/free_energy_selection/，
  文档已同步；mission result 里的旧路径命令直接跑会失败（no free-energy records match）。
- 未跑：含壁自由能两层 Poiseuille（未实现）、3D 球 Laplace、全量 repo 回归（m21929 自述未跑，超单干范围）。

## 6 误差判定（关键量 vs 基准，逐项）

| 关键量 | 实测 | 基准 | 误差 | <15%? | <3%? |
|---|---|---|---|---|---|
| w_10_90（matched） | 4.731 格 | 4.645（解析） | +1.85% | 是 | **是** |
| w_10_90（standard） | 4.430 格 | 4.394（解析） | +0.80% | 是 | **是** |
| σ（matched，平界面） | 0.13580 | 0.14094（解析） | −3.64% | 是 | 否 |
| σ（standard） | 0.12792 | 0.13333（解析） | −4.06% | 是 | 否 |
| S_ifc/u_max（自由能，最差臂） | 7.8e-5 | 门限 0.005 | −98.4% | 是 | 是 |
| S_ifc/u_max（赝势 R4） | 0.0767 | 门限 0.005 | +1434% | **否（FAIL，R4 反证成立）** | 否 |
| ny128 臂 S_ifc（复现性） | 1.505e-04 | 报告 8.725e-06 | 17.3× | **复现失败**（非物理误差） | — |

显式回答「是否<3%」：界面宽度 w_10_90 两臂 **+1.85%/+0.80%，<3% 成立**；表面张力 σ 两臂
**−3.64%/−4.06%，<3% 不成立**（<15% owner 带内）；准则③门限判定通过。无外部文献基准（原因：该锚点
基准裁判 0 行，比较对象为解析锚+已提交 R4 对照，已如实声明）。

**判级 L3**：真代码路径（输入→计算→输出，经主求解器自由能模型）+已提交 R4 对照+测试+决策记录=系统集成；
L4 被「基准裁判 0 行」与「ny128 臂不可复现」两项阻断。verdict 已落表（id=1005，gate 待自动裁定）。
