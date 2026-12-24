# R155 测试派单 · TensorLBM 冒烟验证与缺陷记录（m35032）

## ① 案例介绍（物理背景 / 几何 / 参数）

本单为 **R155 测试派单**：验证智能体 harness 全回路（读仓 → 执行 → 外部验证 → 报告 → 提交）在
TensorLBM 仓上可闭环。物理背景：TensorLBM 是格子玻尔兹曼（LBM）求解器库，冒烟对象选
`tests/test_aa_layout_xval.py`（AA 布局交叉验证套件），该套件覆盖：

- 生产内核与 OSS 参考实现的布局/索引公式位精确一致性（parity）；
- 奇偶布局写读往返恒等性、npop 堆叠无串扰、稠密往返不丢掩码槽位；
- Poiseuille 流与解析解及生产内核的一致性（数值基准）。

| 参数 | 值 |
|---|---|
| 仓库 / 分支 | TensorLBM / agent/m35032（基线 ba3a0b61b） |
| Python | 3.11.6 |
| 执行器 | pytest（timeout 240 s，单节点本机） |
| 白名单 | docs/, artifacts/（本单不修源码） |

## ② 怎么做的（方法 / 流程 / 工具链）

1. `git status` 确认工作树干净，`git log` 取基线提交号；
2. `python -m pytest tests/test_aa_layout_xval.py -v --no-header`（timeout 240 s）跑冒烟套件；
3. 对失败用例抓取 traceback 定位根因；
4. matplotlib 生成结果图（artifacts/m35032/fig_test_results.png）；
5. 报告经 API 发布，产物 commit 入分支。

## ③ 计算结果（数字表，程序化注入）

套件总耗时 **6.89 s**，10 个用例：**4 passed / 1 failed / 5 skipped**。

| 用例 | 结果 |
|---|---|
| test_lattice_constants_match_upstream | SKIPPED |
| test_index_formula_bit_exact_against_oss[npop1-1] | SKIPPED |
| test_index_formula_bit_exact_against_oss[npop2-2] | SKIPPED |
| test_parity_accessors_bit_exact_against_oss[npop1] | SKIPPED |
| test_parity_accessors_bit_exact_against_oss[npop2] | SKIPPED |
| test_write_then_read_opposite_parity_is_identity | PASSED |
| test_npop_stacking_has_no_crosstalk | PASSED |
| test_dense_roundtrip_drops_no_masked_slot | PASSED |
| test_poiseuille_matches_analytic_and_production_kernels | PASSED |
| test_production_simulation_class_runs_on_lbt_layout | **FAILED** |

**失败根因**（tests/test_aa_layout_xval.py:142）：
`TypeError: LBMSimulation.__init__() got an unexpected keyword argument 'layout'`
——测试契约要求生产类 `LBMSimulation` 接受 `layout` 关键字参数，生产类未实现该入口，
属**测试与生产 API 失配**（真实缺陷，非数值误差）。本单白名单不含 src/，未修改源码，
如实记录待后续派单修复。

## ④ 结果图

- 图 1（artifacts/m35032/fig_test_results.png）：套件结果分布（passed/failed/skipped）。
- 无场量云图理由：本单为 harness 测试派单，未运行 CFD 算例；Poiseuille 解析解对比已由
  通过用例 `test_poiseuille_matches_analytic_and_production_kernels` 在测试内部完成
  （测试自带容差门，PASSED）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. 5 个 SKIPPED 均为 OSS 上游参考缺失（parity 位精确对比需外部 OSS 检出），非失败；
2. 失败用例暴露的 API 失配若被 CI 静默跳过会掩盖问题，建议后续单在 src/ 白名单下补
   `LBMSimulation.__init__` 的 `layout` 入口或修正测试契约；
3. 冒烟只覆盖 AA 布局一个套件，不代表全仓健康度。

## ⑥ 误差判定

本单为 harness 测试派单，**未计算任何物理量**，故「关键量 vs 基准误差 <3%」不适用
（声明原因：无物理基准量）。唯一量化门 = 测试套件自身：可执行用例 4/5 通过；
唯一失败为 TypeError（API 契约），非数值误差。数值侧 Poiseuille 解析对比在测试内
按测试自带容差通过。honest 结论：**harness 回路 PASS（读/跑/验证/报告/提交全通），
附带 1 个真实缺陷记录**。
