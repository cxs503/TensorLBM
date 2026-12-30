# X201 findings — X06 定常门三处 fail-open 最小修复提案

## 2026-12-30T15:23:11Z — 预注册审计完成（容器内静态回放，0 求解器步、0 远端作业、0 节点·小时）

- 预注册 `prereg/X201.json`（kind: audit, target: X06）先于任何运行写入；HYPOTHESES.jsonl 已追加。
- 范围：6 个确定性合成序列（3 个 X06 fail-open 反例 + 正控件 + ramp + 大振幅振荡），对旧 X06 门、修复门、X53 fail-closed 参考门三跑。
- 交付物（只新增文件，不改既有文件）：`tools/suboff_accuracy/x201_x06_stationarity_fix.py`（修复后等价门 `check_stationarity_fixed` + 精确 unified diff 常量 `FIX_DIFF` + 自检 CLI）、`tools/suboff_accuracy/x201_test_x06_stationarity_fix.py`（16 项反例/控件测试）、本文件与 `X201_x06_stationarity_fix.json`。

### 三处 fail-open 与最小修复（只触及 3 个代码区域）

| # | 缺陷（X53 复现） | X06 旧行为 | 最小修复 |
|---|---|---|---|
| FIX-1 | 缺「采样窗口 ≥ 20% 总步数」前置 | 150/1000=15% 窗口仍判常 | 新增窗口前置，不足 20% 直接判未定常 |
| FIX-2 | CI95 分块用「步数 ÷ 秒数」 | dt=2、FTT=10s 时 10 步块把反号 5 步块两两平均成零 | 分块单位改为 steps/FTT = flow_through_time/dt |
| FIX-3 | 0 完整 FTT 块回退成 8 等长块 + 缺 CI 判过 | 80 样本/FTT=100 步 → 0 块 → 回退 8 块 CI95=0.003% 判常 | 删除等长块回退；CI 项必须存在（非 None）才判过 |

### 关键数字（全部来自 `X201_x06_stationarity_fix.json`，零手抄）

| 序列 | 期望 | 旧 X06 | 修复门 | X53 参考 | 修复门 CI95% | 修复门块数 |
|---|---|---|---|---|---|---|
| zero_ftt_blocks_equal_block_fallback | 未定常 | true | false | false | None | 0 |
| sample_window_below_20pct | 未定常 | true | false | false | None | 0 |
| nonunit_dt_ftt_block_aliasing | 未定常 | true | false | false | 2.7517 | 16 |
| stationary_positive_control | 定常 | true | true | true | 0.0013 | 18 |
| nonstationary_ramp | 未定常 | false | false | false | 17.7069 | 18 |
| nonstationary_oscillation | 未定常 | false | false | false | 1.8131 | 18 |

- 旧 X06 假接受（fail-open）：3/3（复现 X53 记录的 3/3）。
- 修复门假接受：0/3。
- 修复门 vs X53 参考门分歧：0/6。
- 正/负控件误判：0/3。
- 混叠反例修复门 CI95 = 2.7517%（X53 参考门记录 2.751109170256007%，差 <1e-3，来自 scipy t 值与 X53 圆整 t 表的差异），块数 16（5 步/FTT × 16）。
- 自检 `selfcheck_pass` = true。

### 验证
- 反例/控件测试：16 passed, 0 failed, 0 skipped（1 条第三方 anyio/pytest 弃用告警，非本单代码）。
- 修复门返回 schema 与 X06 逐键一致（`test_fixed_return_schema_matches_x06`）。
- `FIX_DIFF` 绑定 3 个修复区域并删除等长块回退与 None-pass（`test_fix_diff_binds_three_regions`）。

### 严重性与处置
- **HIGH（阻塞 SP1 误差预算）**：X06 三处 fail-open 会让未定常 C_T 被判常并混入 SP1 误差预算，直接污染「SUBOFF 主锚 C_T 相对实验偏差」工程指标。
- 处置：request changes to X06 before reuse as a protocol-compliance gate；最小修复 diff 见 `x201_x06_stationarity_fix.py::FIX_DIFF`，由协调官决定合入路径。独立复核待异模型验证单。

### 未做与限制
- 无求解器运行、无远端作业、无物理 C_T 精度声明；本单只修「定常判定」这一前置门，不改变任何 C_T 数值。
- 修复门与 X53 参考门在混叠反例的 CI95 有 <1e-3 的 t 值来源差异（scipy vs 圆整表），判定一致。
- 执行者不得自批：结论为「偏差 + 参考资格说明」，工程验收留给异模型验证单。
