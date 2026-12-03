# m29612 CASE-RT-INSTABILITY-ATWOOD 交差审计（m29636，board-audit）

**对象**：m29612（`case-rt-instability-atwood-r2-rework1`，TensorLBM，succeeded，PR#3218 已并 main，commit 4f7c7c750）。
**性质**：交差核验单（非重做）。m29612 是 m29470 的返修轮 1——不重做物理，把锚点 `CASE-RT-INSTABILITY-ATWOOD` 的证据链补齐到机器可复核（本树真实重跑入口 + 复跑测试 + 新工件 + result.json 证据束）。
**审计结论**：**L4（基准验证）**，verdict id=1114 已落 `tensor_maturity_verdicts`（verdict_by=board-audit）。基准数字经独立重推全部坐实；发现 1 个非阻塞新缺陷（测试隔离）+ 1 个持续登记缺口（基准表缺行）。

## ① 案例介绍（物理背景/几何/参数表）

重流体（φ=+1）压在轻流体（φ=−1）之上，重力向下，界面带单模扰动 `y_int(x)=ny/2+η0·cos(kx)`，`k=2π/λ`。线性正模增长率闭式解（Rayleigh 1883；Taylor 1950；粘性修正 Chandrasekhar 1961 §92）：无粘 `σ=√(A·g·k)`，等运动粘性 `σ_visc=√(A·g·k+ν²k⁴)−ν·k²`，Atwood 数 `A=(ρ1−ρ2)/(ρ1+ρ2)`。锚点取 **A=1/2**（ref_lock 锁定，含 Tryggvason 2011 Crossref 记录哈希）。

门控参考点参数（全部取自工件 `runs/m29612/rt_full/A050_l064_g2e-4/case.json`，零手抄）：

| 参数 | 值 | 说明 |
|---|---|---|
| A | 0.5 | 锚点锁定值 |
| λ | 64 | 波长（格点） |
| g | 2.0e-4 | 重力（格点单位） |
| ν | 0.005 | τ=0.515 → ν=(τ−1/2)/3 |
| k | 0.09817477042468103 | 2π/λ（闭式重算一致） |
| layers | 8.0 | 每侧 8λ，ny=512 |
| η0 | 0.01·λ | 初始振幅 |
| 界面 | Allen-Cahn（ac_width=2.0, mobility=20.0, σ=3e-4） | 有界相场，φ∈[−1,1] |
| 判据 | \|σ_sim/σ_visc−1\| ≤ 15% | 算例池预注册门 |

## ② 怎么做的（方法/流程/关键设置/工具链）

审计四步，全部独立于被审代码路径：

1. **取证**：读 m29612 工作树（@4f7c7c750 = origin/main c080c0bb9 + docs-only commit）、mission result（DB）、tensor_reports id=26803、既有 verdict 1010/1099（同锚点前两次 board-audit，均被 gate 以「工件缺失」reopened 到 L1——m29612 正是修这个缺口）。
2. **工件存在性**：脚本核验 result.json 所列 25 个 run_artifacts + 5 个 impl_files + entry 共 31 路径，missing=[]；impl 非占位（rayleigh_taylor.py 625 行/23 函数，allen_cahn_lbm.py 598 行）；integration_caller 坐实（mcmp_verification_surface.py:517 `verify_rayleigh_taylor` → :551 `run_rayleigh_taylor`）。
3. **基准独立重推**（`docs/m29636/make_audit_bundle.py`，只读工件）：从原始 history.csv 对预声明主窗（a/λ∈[0.02,0.08]，n=85，steps 276–780）做 ln a 最小二乘，独立重算 σ_sim；闭式 σ_visc 独立重算；与 result.json 声称值比对。
4. **repro_cmd 复跑**：quick 七算例（独立输出目录，不覆盖被审工件）+ 三测试文件 pytest。

工具链：python3 + numpy-free 纯标准库最小二乘 + matplotlib（图）+ psql（DB 取证）。重计算未上集群（全部 <8 核 <10min 短测试，本机合规）。

## ③ 计算结果（数字表，程序化注入自 audit_numbers.json，零手抄）

**门控数字（全量参考点 A050_l064_g2e-4，n_steps_run=2526）**：

| 量 | 值 | 来源 |
|---|---|---|
| σ_viscous（ref，闭式） | 3.085464497242449e-03 | 审计独立重算，与 ref_lock 逐位一致 |
| σ_inviscid（ref，闭式） | 3.1332853432887507e-03 | 审计独立重算 |
| σ_sim（got，工件声称） | 2.772472580044335e-03 | case.json |
| σ_sim（got，审计独立重推） | 2.7724725632275403e-03 | history.csv 最小二乘，rel_dev=6.07e-09 |
| 误差（审计重推） | **−10.144078%** | 门 ≤15% → **PASS** |
| 与已提交 KD_l064 工件 | **逐位一致**（σ_sim 与 err 全等） | 确定性复现坐实 |
| φ 有界性 | [−1.0, 1.0] | Allen-Cahn 有界性成立 |

**quick 七算例（smoke，≤400 步，启动瞬态内，门列仅参考；审计复跑 7/7 数字逐位复现）**：

| case | σ_sim | σ_visc | err% | 门 |
|---|---|---|---|---|
| A050_l064_g2e-4 | 2.54479e-03 | 3.08546e-03 | −17.52 | ✗ |
| A050_l096_g3e-4 | 2.71124e-03 | 3.11194e-03 | −12.88 | ✓ |
| A050_l128_g4e-4 | 2.70789e-03 | 3.12126e-03 | −13.24 | ✓ |
| A050_l064_g2e-4_tau505 | 2.60244e-03 | 3.11726e-03 | −16.52 | ✗ |
| A050_l064_g2e-4_tau530 | 2.47686e-03 | 3.03838e-03 | −18.48 | ✗ |
| A050_l064_g1e-4 | nan（窗内样本不足） | 2.16790e-03 | — | ✗ |
| A050_l064_g2e-4_legacy | 2.69471e-03 | 3.08546e-03 | −12.66 | ✓（φ∈[−1.07,1.07] 无界漂移，已知） |

3/7 在 15% 内——与 run_case.py docstring 预声明的 smoke 性质一致，非回归。

**测试复跑（审计 2026-12-02）**：test_rt_atwood_case_bundle 6 passed；test_rayleigh_taylor 14 passed + 2 failed（origin/main 既有，legacy BGK 相质量路径，模块 docstring 已记录无界）；test_rayleigh_taylor_twofluid 22 passed + 1 xfailed。**新发现**：三文件合并单次 pytest（即 result.json 里 repro_cmd 的字面命令）额外失败 `test_reference_velocity_is_boussinesq_symmetric`——顺序相关测试隔离缺陷（单跑/按文件跑均通过），非求解器缺陷，非阻塞。

## ④ 结果图

- `fig1_amplitude_growth.png`：界面振幅 a_zc/λ 随步数增长（被审 history.csv 原始 422 样本）+ 解析指数 a0·exp(σ_visc·t) 叠加 + 主窗标注。
- `fig2_sigma_ref_vs_got.png`：全算例 σ_sim vs σ_viscous（log-log），15% 门带标注，门控全量点（红方）−10.14% 在带内。

## ⑤ 注意点（坑/局限/适用范围）

1. **基准表缺行（持续缺口）**：`tensor_benchmark_cases` 对 anchor_slug=CASE-RT-INSTABILITY-ATWOOD 为 **0 行**——任务指定的唯一裁判表无记录，本审计与前两次 board-audit（1010/1099）均回退到仓内预注册门（15% 容差 + ref_lock 闭式参考 + Crossref DOI 锁）。这是**登记缺口而非能力缺口**；本单为核验单不代行返修，已在 verdict evidence.gaps 中如实记录。
2. **repro_cmd 字面命令的测试计数**：mission 声称「14 passed + 2 既有失败」对应按文件跑；repro_cmd 字面合并跑为 41 passed/3 failed/1 xfailed（第 3 个失败=测试隔离缺陷，见 §③）。mission 报告未披露该差异——轻微文档不精确，不影响门控结论。
3. **2 个既有测试失败**（legacy BGK 相质量守恒）非 m29612 引入（clean main 复现），门控算例走有界 Allen-Cahn 路径；建议后续单修。
4. **−10.14% 非 <3%**：平台严判据 3% 不达，锚点判据 15% 达——报告 §⑥ 已如实区分，未粉饰。
5. 本 Boussinesq 模型对 (φ,y)→(−φ,−y) 对称，不能复现两流体势流模型的泡/尖不对称（run_case.py 预声明，泡尖速度仅作无门诊断）。
6. 集群重跑 cj7066 在 n330 staging 失败但队列记 succeeded rc=0（节点无 github.com 出口）——m29612 已如实记录该记账缺陷；全量参考点改本树前台重跑（30s 墙钟），与已提交工件确定性一致。

## ⑥ 误差判定（逐项 vs 基准，显式回答）

| 关键量 | ref | got | 误差 | 锚点判据 15% | 是否 <3% |
|---|---|---|---|---|---|
| σ（门控，A050_l064_g2e-4 全量） | 3.085464497242449e-03 | 2.772472580044335e-03 | **−10.144%** | **PASS** | **否**（−10.14% > 3%） |
| σ（KD_l064 kδ 阶梯参考） | 同上 | 同上（逐位一致） | −10.144% | PASS | 否 |
| quick 七算例（smoke，非门控） | 各 2.17e-3…3.12e-3 | 见 §③ 表 | −12.66%…−18.48%（1 例 nan） | 3/7 在带内 | 否 |

- 基准出处：闭式线性增长率（Rayleigh/Taylor/Chandrasekhar），经 ref_lock 机器锁定 + Tryggvason 2011 Crossref 记录；非自声明。
- 独立重推 rel_dev=6.07e-09（浮点累加序差异量级），闭式 ref 逐位一致——**报告数字全部坐实，无虚标**。
- 显式回答：门控量误差 −10.14%，**不 <3%**（平台严判据），但在锚点预注册 15% 容差内 → 按锚点判据 PASS。3% 非本锚点判据，已如实声明。

**判级**：L2（真实现 输入→计算→输出，本树新跑坐实）✓；L3（integration_callers：mcmp J3 门 + case-pool 驱动）✓；L4（完整算例 + 误差分析 + 可复现：repro_cmd 复跑 7/7 逐位复现、全量与已提交工件逐位一致）✓ → **level=4**。附百页报告不改变级别，级别=功能实质；本锚点功能实质=基准验证级算例。
