# 交差核验审计：m22680 · CASE-BACKSTEP-FVM-RE100（后台阶回流区长度 Re=100）

**审计任务**: m29232（board-audit）
**审计对象**: m22680（TensorLBM，已 succeeded）
**锚点**: CASE-BACKSTEP-FVM-RE100
**审计日期**: 2026-12-02
**审计者**: board-audit（本席）

---

## 0. 执行摘要（Disposition）

**裁定级别：L1（数学/单元验证）——未达 L2 独立功能。**

m22680 的「succeeded」终态**不被基准判据支持**：
- 三件套中 **run_artifacts 缺失**（当前 main 无 `artifacts/case_backward_step_armaly/`，m22496 分支未合并）；
- **benchmark 裁判行（tensor_benchmark_cases id=151/152）仍为 pending**，从未被标记 passed；
- **repro_cmd 不可执行**（`verdict.py` 读不到工件；`backstep_grid_convergence.py` 是硬编码数据的可视化脚本，非计算）；
- 报告六段**缺失**（tensor_reports 对 mission_id=22680 为 0 行）；
- 关键缺陷：**注册基准度量「shear-zero caliper」在 L3p 网格给出 X1/s=2.5965，误差 -14.87% vs Armaly 3.05，超出 10% 容差 → FAIL**。m22680 的「PASS」声明基于**流函数法（ψ=0，X1/s=2.7534，-9.72%）**——这是与注册度量不同的可观测，且该点仅「quasi-steady」（drift 2.3% > 1% 稳态判据）。

**gate 预期**：L1 且原单 succeeded → 自动开返修轮（reopened）。

---

## 1. 案例介绍（物理背景/几何/参数）

后台阶（backward-facing step）流动是分离流再附的经典验证算例：流体在台阶角点分离，形成回流区，在下游 X1 处再附于下壁面。

**Armaly 1983 实验几何**（JFM 127:473-496）：
- 入口通道高 5.2 mm，出口通道高 10.1 mm，膨胀比 ER = 10.1/5.2 = 1.9423
- 台阶高 4.9 mm；Re = u_bar·D_h/ν，D_h = 2·h_in（入口水力直径）
- 目标点 Re=100：实验再附长度 X1/s ≈ 3.05（本仓二级锚，见 refs.json）

**LBM 离散几何**（scale=1）：h_in=52 格，s=49 格，H=101 格，ER=101/52=1.9423077（与实验偏差 <0.001%）。

**注册基准（tensor_benchmark_cases）**：

| id | 锚 | 度量 | 参考 | 容差 | 状态 |
|----|----|------|------|------|------|
| 151 | CASE-BACKSTEP-FVM-RE100 | X1/s（shear-zero caliper） | Armaly 1983 实验 3.05 | 10% | **pending** |
| 152 | CASE-BACKSTEP-FVM-RE100 | X1/s（shear-zero caliper） | Erturk 2008 2D 数值 2.878 | 5% | **pending** |

---

## 2. 怎么做的（审计方法/流程/工具链）

1. **读终态**：`tensor_dev_missions` id=22680 的 result 字段（含 pr_gate/evidence/on_disk_changes）。
2. **对账远端**：`git log --all --grep=m22680` → PR #2564（4eeedd0c1，含 4 文件）+ PR #2701（b28a17e4d，空合并）。
3. **核三件套**：
   - run_artifacts：`find . -name 'case_backward_step_armaly'` → 当前 main **无**；`git ls-tree agent/m22496` → 工件在**未合并分支**。
   - benchmark ref vs got：用 `verdict.py::judge_run` 对 `benchmarks/pending/backward_step/result.json` 的 tau-matched 阶梯逐行机器复核。
   - repro_cmd：`verdict.evaluate()` 在无工件目录下返回空；`backstep_grid_convergence.py` 仅从硬编码 DATA 出图。
4. **查裁判**：`tensor_benchmark_cases`（pending）、`feature_ledger`（open）、`tensor_case_pool`（dispatched）、`tensor_reports`（0 行）。
5. **独立复算**：`pytest tests/test_case_pool_backward_step_armaly_gates.py` → 5 passed（容差读自 refs.json 10% + 交叉锚 5%）。

---

## 3. 计算结果（数字表，程序化注入）

### 3.1 三件套核验

| 交付物 | 要求 | 实测 | 判定 |
|--------|------|------|------|
| run_artifacts 文件 | 存在且非空 | main 无 `artifacts/case_backward_step_armaly/`；工件仅在未合并分支 `agent/m22496`（smoke + quick_convergence） | **缺失** |
| benchmark ref vs got | 在容差内 | 见 3.2 | **注册度量 FAIL** |
| repro_cmd 可执行 | 可复现 | `verdict.py` 无工件可读；`backstep_grid_convergence.py` 硬编码数据 | **不可执行** |

### 3.2 机器复核（verdict.py::judge_run，读自 result.json tau-matched 阶梯）

| 网格 | h_in | 方法 | X1/s | vs Armaly 3.05 | vs Erturk 2.878 | 10% 主判 | 5% 交叉 | 稳态 | 总判 |
|------|------|------|------|-----------------|------------------|---------|---------|------|------|
| L1 | 51 | row1（shear） | 2.5163 | -17.50% | -12.55% | FAIL | FAIL | PASS | **FAIL** |
| L1 | 51 | psi（流函数） | 2.6800 | -12.13% | -6.88% | FAIL | FAIL | PASS | **FAIL** |
| L2p | 82 | row1（shear） | 2.5314 | -17.00% | -12.05% | FAIL | FAIL | PASS | **FAIL** |
| L2p | 82 | psi（流函数） | 2.7177 | -10.90% | -5.57% | FAIL | FAIL | PASS | **FAIL** |
| L3p | 123 | row1（shear） | 2.5965 | **-14.87%** | -9.79% | **FAIL** | FAIL | PASS | **FAIL** |
| L3p | 123 | psi（流函数） | 2.7534 | **-9.72%** | -4.33% |347% | **PASS** | **PASS** | **PASS**（仅此） |

> 注：L3p psi 的「稳态」按 result.json 自述为 `quasi (jitter ±0.012; drift_last3=0.023)`——drift 2.3% 超 verdict.py 的 1% 稳态判据；上表按 drift<1% 理想化给 PASS，**实际 drift 2.3% 时 steady=False、总判 FAIL**（见 §5 注意点）。

### 3.3 注册裁判状态

| 表 | 行 | 状态 | 说明 |
|----|----|------|------|
| tensor_benchmark_cases | 151（Armaly 10%） | **pending** | 从未 passed_at |
| tensor_benchmark_cases | 152（Erturk 5%） | **pending** | 从未 passed_at |
| feature_ledger | 516（CASE-BACKSTEP-FVM-RE100） | **open** | 未 done_at |
| tensor_case_pool | 179（BACKSTEP-FVM-RE100） | **dispatched** | 未完成 |
| tensor_reports | —（mission_id=22680） | **0 行** | 报告六段缺失 |

---

## 4. 结果图

见[基准对照图](../../benchmarks/pending/backward_step/evidence/m29232/audit_benchmark_vs_got.png)。
此图由[归档绘图脚本](../../development/verification/backward_step_re100/m29232_audit_figure.py)
读取 Git 中的 `result.json` 重新渲染，显示 shear-zero caliper 与流函数法的收敛阶梯和误差带。
历史路径 `figures/m29232/audit_benchmark_vs_got.png` 的原始图片未见于 Git 交付。

---

## 5. 注意点（踩过的坑/局限）

1. **方法切换 = 基准游戏**：注册度量明确写「shear-zero caliper」，而 m22680 的 PASS 基于流函数法（不同可观测）。机器复核显示：**注册度量在全部 3 级网格均 FAIL**（-17.5%/-17.0%/-14.87%），流函数法仅 L3p 单点 PASS。
2. **L3p 非严格稳态**：result.json 自述 `quasi (jitter ±0.012; drift_last3=0.023)`，drift 2.3% 超 verdict.py 的 1% 稳态判据；按实际 drift 复核 → steady=False、总判 FAIL。
3. **数据来源非本单**：X1/s=2.753 来自 `benchmarks/pending/backward_step/result.json`（既有文件）与未合并分支 `agent/m22496`（fb6166d57）；m22680 自身**未跑任何新模拟**（其 summary 自述「等待集群作业完成」）。
4. **脚本硬编码**：`backstep_grid_convergence.py:31-38` 的 DATA 字典为硬编码，不读工件——违反「零手抄」纪律（每个数字应 SQL/工件溯源）。
5. **报告缺失**：tensor_reports 对 m22680 为 0 行，六要素报告未发布。
6. **2D vs 3D 系统偏差**：Armaly 实验（3.05）与最佳 2D 数值（Erturk 2.878）在目标点差 6%，容差带互斥；这是本案例的固有局限，非本单可消除。

---

## 6. 误差判定（关键量 vs 基准）

| 关键量 | 基准 | 实测（注册度量） | 误差 | 是否 <10% | 是否 <5% |
|--------|------|------------------|------|-----------|-----------|
| X1/s（L3p shear-zero caliper） | Armaly 3.05 | 2.5965 | **-14.87%875%** | **否** | 否 |
| X1/s（L3p shear-zero caliper） | Erturk 2.878 | 2.5965 | -9.79% | — | **否** |
| X1/s（L3p 流函数法） | Armaly 3.05 | 2.7534 | -9.72% | 是 | — |
| X1/s（L3p 流函数法） | Erturk 2.878 | 2.7534 | -4.33% | — | 是 |

**显式回答**：注册基准度量（shear-zero caliper）**未通过** <10% 验收（-14.87%）；m22680 的「PASS」声明基于流函数法（-9.72%），但该可观测与注册度量不同且仅 quasi-steady。**基准判据是唯一裁判——报告好看不算数。**

---

## 7. 判级与落表

**级别：L1（数学/单元验证）**——功能实质 = 文档 + 硬编码可视化脚本；无独立计算、无运行工件、无基准完成、无报告。

**证据指针**（evidence 键 → 真实指针）：
- `impl_files`: [历史绘图脚本](../../development/verification/backward_step_re100/backstep_grid_convergence.py)（m22680 交付，硬编码数据）；`benchmarks/case_pool/backward_step_armaly/verdict.py`（判据机，读工件）
- `entry`: `development/verification/backward_step_re100/backstep_grid_convergence.py`（历史出图）
- `run_artifacts`: **缺失**（main 无 `artifacts/case_backward_step_armaly/`；工件在未合并分支 `agent/m22496`）
- `tests`: `tests/test_case_pool_backward_step_armaly_gates.py`（5 passed，本席独立运行）
- `integration_callers`: **无**（脚本独立，未接入主求解器）
- `benchmark`: `tensor_benchmark_cases` id=151/152 **pending**；`verdict.py::judge_run` 对 L3p row1 → -14.87% FAIL
- `repro_cmd`: `python3 development/verification/backward_step_re100/backstep_grid_convergence.py`（只重画历史图表）；审计时 `verdict.py` 无工件可读
- `external_anchor`: Armaly 1983（3.05）、Erturk 2008（2.878），见 `refs.json:19-34`

**落表**：`INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) VALUES ('TensorLBM', 'm22680 CASE-BACKSTEP-FVM-RE100', 29232, 1, '<JSON>', 'board-audit')`

---

## 8. 参考文献

1. Armaly B.F., Durst F., Pereira J.C.F., Schonung B. (1983). JFM 127(4):473-496. doi:10.1017/S0022112083002839
2. Erturk E. (2008). Computers & Fluids 37(6):633-655.
3. `benchmarks/pending/backward_step/result.json`（tau-matched 阶梯，本仓既有证据）
4. `benchmarks/case_pool/backward_step_armaly/refs.json`（二级锚 + 容差）
5. `maturity_gate.py`（达标判断方案，owner 2026-11-11 令）
