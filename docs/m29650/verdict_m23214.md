# Board Audit — m23214 XVAL-LBM-NO-MASS-ANALOGUE-IN-OSS-INVENTORY（R3 交差核验）

审计单 m29650 · 审计人 board-audit · 对象 mission m23214（TensorLBM，status=succeeded，accepted=true，PR 2738 已并入 main）

## 1 案例介绍

锚点 XVAL-LBM-NO-MASS-ANALOGUE-IN-OSS-INVENTORY 源自 TensorBEM「OSS 清单中无质量类比物」实践：在 TensorLBM 中用振荡圆柱算例闭合附加质量（added-mass）验证欠账。m23214 是该锚点第 3 轮（R3）：审计 R2 所用的非定常 Stokes 参考本身，发现其 δ/R 厚了 √2（41%）、k 差 1/√2，修正后对 R2 原始 JSON 重打分。

## 2 怎么做的（审计方法）

- 取证面：tensor_dev_missions（result/changed_files/pr_gate）、tensor_benchmark_cases（anchor 4 条）、tensor_reports、origin/main 树（git ls-tree）、本地 main 检出。
- 逐项核验收三件套：run_artifacts 是否在树、benchmark ref vs got 是否在容差内、repro_cmd 是否可执行。
- 复算：在审计环境重跑 r3/analyze_r3.py 验证可复现性；比对 summary_r3.json 与 REPORT3.md 表格数字。

## 3 计算结果（全部取自已提交工件，零手抄）

| 项 | 值 | 来源 |
|---|---|---|
| C_a（同掩膜，level-1） | 0.9681（vs 精确无粘 C_a=1，偏差 3.19%） | r3/summary_r3.json |
| C_I E1（β=25/50/100） | 1.6850 / 1.5569 / 1.4636 | r3/summary_r3.json |
| 修正后参考 ref_corrected | 1.2775 / 1.1867 / 1.1227 | r3/summary_r3.json |
| C_I 对修正参考误差 | +31.9% / +31.2% / +30.4% | r3/summary_r3.json |
| 参考缺陷幅度 | δ/R 比值 1.4142（=√2）；Γ_re 高估 13.8–24.4%；C_Q 参考比 2.08–2.14 | r3/summary_r3.json |
| 预声明假设 | H1=true，H2=true，H3=null，H4=not_run | r3/summary_r3.json verdicts |
| 测试 | pytest 73 passed（含新增 test_stokes_layer_thickness.py） | mission result |

## 4 结果图

无图。理由：本单是交差核验（审计）任务，不产生新模拟；全部数字来自 m23214 已提交工件（r3/summary_r3.json 与 REPORT3.md 表格逐项一致），无新场量可画。

## 5 验收三件套核验结论

1. **run_artifacts：真存在。** r3 目录 7 个文件（REPORT3.md、analyze_r3.py、make_figures_r3.py、predeclared.json、run_r3.py、summary_r3.json、summary_r3.md）全部在 origin/main（git ls-tree 确认）；runs/ 下 5 臂原始数据与 reference/potential_grid.json 在树。REPORT3.md 六段（⓪①②③④⑤⑥）齐全，另有 ⑦ Reproduce 段。
2. **benchmark ref vs got：数字真，但基准未闭合。** tensor_benchmark_cases 该锚点 4 条（id 122–125：analytic_cylinder_added_mass c_a tol 0.15；periodic_box_R8_LR16 c_a tol 0.15；periodic_box_R16_LR16 c_a tol 0.03；oss_inventory_probe mass_analogue_hits tol 0）**全部 status=pending**。R3 诚实结论：对修正后参考 C_I 误差 +30.4…+31.9%，超 owner 15% 门（honest FAIL），3% 口径亦 FAIL。C_a 同掩膜 0.9681 对精确值 1 偏差 3.19%（15% 门内），但 mission 未将其标记 passed。
3. **repro_cmd：部分成立（PARTIAL）。** 审计环境重跑 `python3 r3/analyze_r3.py` 崩溃（line 357，resolution_fit 的 p 为 None，疑审计环境缺 numpy）；已提交的 summary_r3.json 与 REPORT3.md 表格数字逐项一致，内部自洽。复现路径未在审计环境干净跑通。

## 6 误差判定（逐项）

- C_I vs 修正参考：+30.4% / +31.2% / +31.9% → **是否 <3%：否**（15% 门：否）。honest FAIL，锚点未闭合。
- C_a vs 精确无粘 C_a=1：3.19% → **是否 <3%：否**（3.19% 略超 3%，15% 门内）。
- 参考缺陷本身：δ/R 比值 1.4142 与 √2 解析值一致（机器可复核：shipped_vs_corrected_reference.delta_ratio=[1.4142]）。

## 7 判级与差异说明

**判级 L3**（系统集成：真代码并入主包+测试；非 L4）。
- 支持 L3：src/tensorlbm/oscillatory_cylinder_inertia.py 的 √2 参考缺陷修复经 PR 2738 并入 main；新增 tests/test_stokes_layer_thickness.py 与修正后的 test_oscillatory_cylinder_inertia.py 进主测试套件（pytest 73 passed）；xval R3 管线消费已提交 r2 原始 JSON。
- 不给 L4 的原因：基准门 honest FAIL（+31% > 15%），4 条 benchmark case 全部 pending，锚点未闭合；L4 要求基准验证通过。
- 附加缺口（不改变级别但如实记录）：① R3 报告未发布（mission report_owed=t、report_id=null；tensor_reports 中挂 mission_id=23214 的 id 20836 是无关的 FVM 溃坝报告，属数据异常）；② repro 脚本在审计环境不可干净执行。

## 8 处置

verdict 已落 tensor_maturity_verdicts（verdict_by=board-audit，level=3，gate_state 待 maturity_gate 自动裁定）。预期 gate 行为：锚点基准未闭合 → 若 gate 以基准闭合为 confirmed 条件，则应判 reopened（返修：修 repro 脚本依赖、补发 R3 报告、按修正参考推进分辨率轴至 15% 门内或给出物理归因）。
