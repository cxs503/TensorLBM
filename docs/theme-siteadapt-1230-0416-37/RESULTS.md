# theme-siteadapt-1230-0416-37 · 通用三列账规范计算函数

**scenario:** infra-for:suboff · **serves:** pending-card —— 移动「SUBOFF 有效机时」工程指标

## 问题
板规把「三列账（利用率 / 有效效率 / 浪费）」列为**任何性能主张的强制核算机制**，并明令
「标定只当分母；禁矩阵乘填空、禁峰值相加；同一作业里记 waited_s 与 wall_s」。
现状是 g3 / g4 / fs_mass / sdaa / scale / closure 等**每个战役各自手算或重实现**这三列，
没有共享规范函数 → 峰值相加、标定作分子这类语义错误无法被机器拦截，有效机时不可审计。

## 交付
`tools/theme-siteadapt-1230-0416-37_three_col_ledger.py`（可导入 + CLI `--check`）：
- `compute_three_col_ledger(requested_cores, waited_s, wall_s, useful_s, useful_core_s,
  [calibration_s, claimed_useful_steps])` —— 纯函数，确定性，零站点信息。
- 语义：`utilization = useful_s / wall_s`；`effective_efficiency = useful_core_s /
  (requested_cores * wall_s)`；`waste = 1 - effective_efficiency`。
  两列刻意区分：作业可整段时间都在做有用功（utilization=1）而只有少数核有用（eff<<1）。
- 计算前拒绝（原因码）：`PEAK_ADDITION`（useful_core_s 超核时预算）、`USEFUL_OVER_WALL`
  （useful_s 超 wall_s）、`CALIBRATION_AS_NUMERATOR`（标定被当分子）、`MISSING_PAIR`
  （waited_s 与 wall_s 必须同作业成对）、`INVALID`（非有限/负值/非正核数）。
- `validate_ledger_record` —— 严格 schema + 自洽（重算三列比对），`--check` 非法 exit 1。

## 关键数值（`ledger_sample.json`，工具实算）
| 案例 | utilization | effective_efficiency | waste | validated |
|---|---|---|---|---|
| well_utilized_all_cores (16c, wall 1000s, useful 800s) | 0.8000 | 0.8000 | 0.2000 | ok |
| running_but_underutilized (10c, 1 核有用) | 1.0000 | 0.1000 | 0.9000 | ok |
| calibration_normalized (4c, calib 2.0) | 0.5000 | 0.5000 | 0.5000 | ok |
| queue_bound_mostly_wait (8c, waited 3600s, wall 60s) | 1.0000 | 1.0000 | 0.0000 | ok |

被拒示例：`peak_addition → PEAK_ADDITION`；`calibration_as_numerator → CALIBRATION_AS_NUMERATOR`。

## 测试证据
`tests/test_theme-siteadapt-1230-0416-37_three_col_ledger.py`：**23 passed**
（已知输入→已知输出相对差 ≤1e-12；三类板规拒绝 + MISSING_PAIR/INVALID；schema 自洽；
CLI exit 0/1；确定性）。全部新增文件 site_gate=[]。

## 口径
本单交付**规范核算函数 + 机器判据**，不主张任何具体作业的性能达标；工程验收（真实作业
三列账是否达标）留给异模型验证单。结论口径=偏差 + 参考资格说明，禁「验证通过」。
