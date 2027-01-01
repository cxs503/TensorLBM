# X339 — Q1 验证欠账跟进：X37 L=240 fast P=16 行零共享复算（X289 残留缺口收口）

## 2027-01-01T09:55:00Z — 容器内静态复算完成（0 求解器步、0 远端作业、0 GPU、0 节点·小时）

**Headline — DONE —** X37 行（L=240 fast P=16，引用 total_h=16.49h / seg=66）逐字段裁决：
**seg=66 精确可复跑**（仓内锚点 + 900 s 单段判据）；**total_h=16.49h 不可复跑**——
仓内复算 16.323133333333335h，引用值高出 1.0119%（600.72 s ≈ 9.10 s/段 × 66 段，
未文档化的每段开销）。row_status=PARTIALLY_REPRODUCIBLE；SP1 应引用 16.3231h
（X119 evidence_rows[2]，grade C，仓内），16.49h 只能当探索性记录。

### 1 案例介绍（对象与判准）
- 对象：X289（`docs/suboff_accuracy/X289_confirm_budget_rerun.md`）定谳的残留缺口——
  X37 补充行「L=240 fast P=16 total_h=16.49h seg=66」的 claimed source
  `tools/suboff_accuracy/x37_confirm_budget.py` 不在仓内
  （`x37_provenance.exists_in_repo=False, reproducible_from_repo=False`），
  X289 只给出「不可复跑」一句，无逐字段裁决。
- 判准（预注册 `prereg/X339.json`，kind=audit，target X289/X37，先于本复算写入）：
  - seg：精确相等（无容差）；
  - total_h 相对差带 [0.5%, 2%]（(cited−recomputed)/cited）；
  - 每段开销带 [5, 15] s；
  - 任一锚点输入缺失/非有限/非正 → fail-closed FAIL，不出裁决数字。

### 2 怎么做的（方法/流程）
1. 锚点 = 仓内 `X119_confirm_budget.json` `evidence_rows[2]`
   （s_per_step=0.244847, steps=240000, wall_s=58763.28,
   wall_h=16.323133333333335, nodes=1, budget_grade=C, L=240.0）。
2. 判据 = 900 s 单段：`tools/suboff_accuracy/sp1_build_budget.py`
   `jobs_900s = math.ceil(wall / 900.0)`。
3. 复算：wall_h = steps·s_per_step/3600；seg = ceil(wall_s/900)。
4. 引用值逐字解析自 X289 md（正则 `total_h=…h seg=…`，绑定原始证据，零手抄）。
5. 逐字段对比 → row_status + SP1 引用口径；fail-closed 门 + 突变测试。
- 工具链：`tools/suboff_accuracy/x339_x37_row_recompute.py`（一键复算，`--out` 可重定向）；
  测试 `x339_test_x37_row_recompute.py`（13 项，含 5 项 fail-closed 突变）。

### 3 计算结果（数字表，程序化注入自 X339_x37_row_recompute.json，零手抄）
| 量 | 仓内复算 | X37 引用 | 判定 |
|---|---|---|---|
| seg | 66 | 66 | 精确一致（ceil(58763.28/900)=66） |
| wall_h / total_h | 16.323133333333335 h | 16.49 h | rel_diff=0.010119（1.0119%），落带 [0.5%,2%] |
| 差值 | 600.72 s | — | ≈9.1018 s/段 × 66 段，落带 [5,15] s |
| 锚点 wall_h 一致性 | 16.323133333333335 | — | 与 committed 值机器精度相等 |
| claimed source 存在性 | exists_in_repo=False | — | 与 X289 定谳一致 |

- row_status = **PARTIALLY_REPRODUCIBLE**；status = PASS。
- SP1 引用口径：引用 `wall_h=16.323133333333335`（X119 evidence_rows[2]，grade C，仓内）；
  **不得引用** `total_h=16.49h`（X37；源脚本缺失，每段开销未文档化）。

### 4 结果图
无场量云图/比较曲线：本单为静态证据审计，0 求解器步、无任何场量或时间序列可绘
（已声明理由）。数字表（§3）即本单全部定量产出。

### 5 注意点（踩坑/局限/适用范围）
- 9.10 s/段的每段开销是**推断**（差值 ÷ 段数），不是测量：X37 源脚本缺失，
  开销来源（checkpoint 写盘/重启/同步）无法从仓内数据区分。
- 本裁决只对 X37 这一行有效；X119 表内其余 4 行的可复跑性不在本单范围。
- 独立性限制：锚点行与判据均来自仓内已合并工件，未独立重测 L=240 吞吐
  （源哈希已漂移，见 X289 source_hash_drift）；待异模型独立复核。

### 6 误差判定
- 本单不产生物理 C_T，无精度声明；裁决对象是预算表数字的可复跑性。
- 关键量 vs 基准：seg 0 误差（精确）；total_h 引用值偏差 +1.0119%（相对仓内复算），
  显式回答「是否 <3%」：**是**（1.0119% < 3%），但该数字仍不得进 SP1 表——
  原因是 provenance（源脚本缺失、开销未文档化），不是数值大小。
