# X289 — 验证欠账：X119 确认算预算规划器在 current main 的独立重跑

## 2026-12-31T10:45:00Z — 容器内静态重跑完成（0 求解器步、0 远端作业、0 GPU、0 节点·小时）

**Headline — DONE —** X119 关键预算数在 current main 全部复现（s/step=0.615219、
wall=41.0146 h、0/5 行可入选、validated_cheapest=null）；但 `x119_confirm_budget.py --check`
**rc=1（FAIL）**：committed 工件已陈旧，唯一字段差 = `evidence_rows[0].current_source_sha256`
（c79f7579b185… → ef5e70c3f607…），根因 = 生产快路径求解器源
`src/tensorlbm/suboff_fast_cpu.py` 在 X119 提交后被 6 个 commit 修改（2026-12-30/31）。
X119 的 fail-closed 门**按设计正确拒绝**把陈旧吞吐当作当前源的有效证据。

### 1 案例介绍（对象与判准）
- 对象：X119 确认算预算规划器（`tools/suboff_accuracy/x119_confirm_budget.py`，commit db4fcfd81，2026-12-29 合并）。
  它是 SP1 确认算的输入：协调官按 SP1 预算表派确认算。
- 判准（X119 冻结）：协议最小 = 2 热身 + 8 采样流经块 = 10 流经；L=240 需 240000 步；5 流经被拒。
- 本单性质：验证欠账（把已合并功能对 current main 复核）；不产生物理 C_T，无精度声明。

### 2 怎么做的（方法/流程）
1. 在 current main 工作树内 `build_payload()` 重建 X119 载荷（只读仓内证据 JSON，零求解器步）。
2. 与 committed `docs/suboff_accuracy/X119_confirm_budget.json` 做字段级 diff。
3. 复算关键数并与 X119 findings 冻结值比对（s/step、wall、envelope、行数、可入选数、cheapest）。
4. 追踪求解器源哈希漂移（measured / committed-current / current 三值）。
5. 检查 X37 维度补全补充的 source_path 在仓内是否存在（可复跑性）。
6. 子进程重跑 X119 自带测试套件。
- 工具链：`tools/suboff_accuracy/x289_confirm_budget_rerun.py`（一键复跑，`--check` 可复验）；
  测试 `x289_test_confirm_budget_rerun.py`。

### 3 计算结果（数字表，程序化注入自 X289_confirm_budget_rerun.json，零手抄）
| 量 | fresh (current main) | X119 冻结值 | 判定 |
|---|---|---|---|
| s_per_step (L=240 单节点六重复均值) | 0.6152190000 | 0.615219 | rel_diff=1.80e-16 PASS |
| wall_h (240000 步) | 41.014600 | 41.0146 | rel_diff=1.73e-16 PASS |
| envelope low_wall_h | 38.968533 | 38.9685 | abs_diff=3.33e-05 PASS |
| envelope high_wall_h | 43.204333 | 43.2043 | abs_diff=3.33e-05 PASS |
| evidence_rows 行数 | 5 | 5 | PASS |
| 可入选行数 | 0 | 0 | PASS |
| validated_cheapest | None | null | PASS |

- 字段级 diff（fresh vs committed）：**1 处**，全部为
  `/evidence_rows[0]/current_source_sha256`（val_diff）：committed=c79f7579b185927f… fresh=ef5e70c3f6072837…。
- 源哈希三值：measured=ce56c58e1ca18398… / committed-current=c79f7579b185927f… /
  current=ef5e70c3f6072837…；`drifted_since_commit=True`，`source_hash_match=False`。
- X37 维度补全补充：claimed source `tools/suboff_accuracy/x37_confirm_budget.py` 在仓内 **exists=False**
  → `reproducible_from_repo=False`（X37 的 L=240 fast P=16 total_h=16.49h seg=66 无法从仓内复算）。
- X119 测试套件：rc=0，passed=50，failed=None。
- X289 测试套件：14 passed / 0 failed / 0 skipped。

### 4 结果图
无场量云图/比较曲线：本单为静态证据审计，0 求解器步、无任何场量或时间序列可绘（已声明理由）。
数字表（§3）即本单全部定量产出。

### 5 注意点（踩坑/局限/适用范围）
- `--check` 在移动中的 main 上**必然**随 `suboff_fast_cpu.py` 每次修改而 FAIL——这是 fail-closed 设计，不是 bug；
  但它意味着 X119 工件只在构建 commit 处有效，SP1 派发前必须重建工件**并**用当前源重测 L=240 吞吐。
- 本单不判定新源的性能是否变化：330 行插入/38 行删除（6 个 commit）可能改变热路径吞吐，
  旧 0.615219 s/step 对新源**不可引用**（门已正确拒绝）。
- X37 的 source_path 缺失是 provenance 缺口：其补充行（16.49h/seg=66）只能当探索性记录，不能进 SP1 预算表。
- 独立性限制：同一执行者重跑同一工具；待异模型独立复核。

### 6 误差判定
- 关键预算数 vs X119 冻结值：s/step rel_diff=1.80e-16、wall rel_diff=1.73e-16、
  envelope abs_diff≤3.33e-05 —— 全部 <3%（实际 <1e-6）。
- 无物理 C_T 基准：本单不产生 C_T，无「C_T vs 实验」误差项（已声明原因）。
- 结论口径：偏差 + 参考资格说明；禁「验证通过」。X119 预算表对 current main 的参考资格 =
  **失效（源哈希漂移）**，需重测后方可再引用。

### 资源
0 求解器步、0 远端作业、0 GPU、0 节点·小时；容器内静态重跑 + pytest。
