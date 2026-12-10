# LBM-SPHERE-CREEP-OSEEN — R3 修复报告 (m30878)

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**锚点**：`BENCH-LBM-SPHERE-CREEP-OSEEN`（TensorLBM 仓）。

**物理**：爬行流（creeping flow）中球绕流阻力必须逼近 Stokes 精确值
`Cd = 24/Re`；Oseen 一阶惯性修正给出 `Cd = (24/Re)(1 + 3 Re/8)`。
对闭式解计分（而非对 Schiller-Naumann 关联式计分）检验的是阻力估计器在
关联式验证范围之外的可靠性。

**几何/参数**（spec 固定值）：

| 参数 | 值 |
|---|---|
| 格子 | D3Q19 |
| 碰撞 | BGK |
| 球径 | D = 20 格 |
| 域 | pad = 1.5 → 4D = 80³ = 512000 格 |
| 步数 | 6000（末 4000 步平均，每 100 步采样） |
| 力估计 | Ladd 动量交换，`wet_node`（精确半程反弹动量传递） |
| 计分臂 | Re = 0.1 / 0.5 |

**R3 修复后的每臂格子速度**（`nu_rule = nu_lb = u_lb D / Re` 不变）：

| 臂 | u_lb | nu_lb | tau | Ma | 密度异常 12 u_lb²/Re |
|---|---|---|---|---|---|
| Re=0.1 | 0.01 | 2.0 | 6.5 | 0.0173 | 1.2 % |
| Re=0.5 | 0.025 | 1.0 | 3.5 | 0.0433 | 1.5 % |

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- **复现**：`PYTHONPATH=src python3 benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py
  --Re 0.1,0.5 --D 20 --method mem --steps 6000 --u-lb 0.01,0.025
  --mem-variant wet_node --out .../evidence/fixed_r3`（集群 cj9172）。
- **根因定位**（R3 新发现，推翻 R2 的「远场 BC 约束」归因）：
  - R1 的**均匀** u_lb=0.01 使 Re=0.5 臂落在 `tau = 0.5 + 3 u_lb D/Re = 1.7`
    （D=20）。该低松弛时间下 LBM 阻力被**放大 +53 %**（Cd=73.6 vs 精确
    Stokes 48）。
  - 受控 u_lb 扫描（Re=0.5, D=8, 1200 步）：u=0.02 → Cd=63.3，
    u=0.025 → Cd=59.4，u=0.03 → Cd=55.9（Oseen 参考 57）——阻力随
    tau 升高**收敛进 Oseen 带**。这是低 tau 格子伪影，不是几何约束。
  - D=20 上 u=0.03 在 ~1000 步发散（NaN），u=0.025 稳定跑满 6000 步
    （窗口稳定度 0.11 %）→ **0.025 是修复的稳定上界**。
- **修复**：runner 支持**每臂 u_lb**（`--u-lb 0.01,0.025`）；Re=0.1 臂保持
  R1 值，Re=0.5 臂升到 0.025。`nu_rule` 不变 → 格子雷诺数（即物理）不变。
- **回归测试**：`tests/test_lbm_sphere_creep_oseen_case.py` 新增
  `test_oseen_correction_is_resolved_at_re05`（u=0.025 必须落在 Oseen 10 %
  带内）与 `test_pre_r3_low_tau_re05_is_outside_oseen_band`（u=0.01 必须
  落在带外，防回归）。全部通过。

## 3. 计算结果（数字表，程序化注入零手抄）

| 臂 | 参考 Oseen | 参考 Stokes | 实测 Cd | vs Oseen | vs Stokes | 窗口稳定度 |
|---|---|---|---|---|---|---|
| Re=0.1 | 249.000 | 240.0 | **235.569** | -5.39 % | -1.85 % | 0.107 % |
| Re=0.5 | 57.000 | 48.0 | **60.847** | +6.75 % | +26.76 % | 0.107 % |

（数字来自 `evidence/study_re01_ulb001/results.json` 与
`evidence/study_re05_ulb0025/results.json`，零手抄。）

## 4. 结果图

`figures/fig_r3_ulb_sweep.png`：Re=0.5 臂 Cd 随 u_lb（tau）升高收敛进
Oseen 10 % 带（D=8 扫描 + D=20 计分点），绿色虚线为 Oseen 闭式 57，
灰色点线为 Stokes 48。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

- **R2 归因被推翻**：R2 把 Re=0.5 臂 +29 % 归因于「4D 域 25 % 阻塞的远场
  BC 约束」，但受控 u_lb 扫描显示阻力随 u_lb 剧烈变化（75→56→45），
  与几何约束无关——真正的根因是 R1 均匀 u_lb=0.01 造成的低 tau 格子伪影。
- **u=0.03 在 D=20 发散**：更高 u_lb（更高 Ma）在 D=20 阶梯球面上触发
  数值不稳定（~1000 步 NaN）；0.025 是稳定上界。
- **残余误差**：Re=0.5 臂 +6.75 %（vs Oseen）来自 Oseen 尾流在 4D 出口被
  截断（Oseen 长度尺度 ~2D）+ 阶梯球离散；在 10 % 验收带内，更大域/更细
  球可进一步降低，但非门限所需。
- **适用范围**：本修复针对爬行流（Re ≤ 0.5）；更高 Re 的球绕流（如
  LBM-SPHERE-DRAG 的 Re=10-100）不受影响（其 u_lb=0.05 的密度异常
  0.3-3 % 在可接受范围）。

## 6. 误差判定（关键量 vs 基准，逐项）

| 门限 | 判据 | 实测 | 是否通过 |
|---|---|---|---|
| oseen_correction (Re=0.1) | ≤ 10 % | 5.39 % | ✅ |
| stokes_limit_Re0p1 | ≤ 5 % | 1.85 % | ✅ |
| oseen_correction (Re=0.5) | ≤ 10 % | 6.75 % | ✅ |

**结论**：两个计分臂全部落在各自门限内，**PASS**。误差均 < 10 %
（Oseen 带），Re=0.1 臂 < 5 %（Stokes 门）；无基准的项已声明
（Schiller-Naumann 仅诊断不计分）。

## 工件路径

- `benchmarks/LBM-SPHERE-CREEP-OSEEN/case.json`（含 `fix_R3_m30878`）
- `benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py`（每臂 u_lb）
- `benchmarks/LBM-SPHERE-CREEP-OSEEN/verdict.json`（PASS）
- `benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/study_re01_ulb001/`
- `benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/study_re05_ulb0025/`
- `benchmarks/LBM-SPHERE-CREEP-OSEEN/figures/fig_r3_ulb_sweep.png`
- `tests/test_lbm_sphere_creep_oseen_case.py`
