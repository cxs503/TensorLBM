# T08 FLOP 记账修正落地 — 报告（theme-siteadapt-1231-0441-13）

## 选定任务（CLAIMS 登记行逐字）
{"task_key": "theme-siteadapt-1231-0441-13", "theme": "SITE_ADAPT", "topic": "T08-flop-fix-landing", "title": "T08 FLOP 记账修正落地：t08_perf_regression_micro.py 的 throughput_gflops 用 1834N/步 理论常数（m37255 审计已证 45.4% 高估，M 是 19x29 非 29x29）——容器内独立复算 + 修正版（只报实测 steps_per_sec + 理论值标注）+ 回归测试", "accept": "容器内独立复算 differentiable_step_gemm 单步实际 FLOP=1261/cell 与 1834N 理论值偏差 45.4%；修正版输出 JSON 含 measured_steps_per_sec 且 throughput_gflops 明确标注 theoretical；pytest>=3 通过；0 远端作业；新增文件 site_gate=[]", "repo": "TensorLBM", "mission": "m37314", "scenario": "infra-for:suboff", "serves": "pending-card — 移动 SUBOFF 生产算例吞吐回归 FLOP 记账精度指标（防 throughput_gflops 高估导致回归门误判）", "ts": "2026-12-31T09:27:48Z"}

## 实际命令与退出码
- `python3 benchmarks/theme-siteadapt-1231-0441-13_t08_flop_verify.py --steps 10 --grid 8` → rc=0，输出 `P=[4, 19] M=(19, 29) actual=1261 t08_claimed=1834 overestimate=1.4544`
- `python3 benchmarks/theme-siteadapt-1231-0441-13_t08_corrected_micro.py --steps 10 --grid 8` → rc=0，输出 `FP64: 0.19 theoretical GFLOPS, 291.2 steps/s (measured)`
- `python3 -m pytest tests/test_theme_siteadapt_1231_0441_13_t08_flop_fix.py -v` → rc=0，5 passed / 0 failed / 0 skipped

## 关键数值（原样引用）
- P 形状 = (4, 19)；M 形状 = (19, 29)
- 实际单步碰撞 FLOP/cell = 1261（P@f=152 + M@[f;rho;J;K]=1102 + K=7）
- t08 声称 = 1834/cell（M 误按 29×29=1682）
- 高估比 = 1.4544012688342585（45.4%）
- 容器 FP64 steps/s（grid=8, steps=20 三跑均值）= 278.7；BF16 = 277.4
- 修正后 FP64 理论 GFLOPS = 0.188；t08 声称 = 0.513

## 测试证据
- `tests/test_theme_siteadapt_1231_0441_13_t08_flop_fix.py`：5 项测试全过（矩阵形状、高估比、实测指标、修正值低于 t08 声称、BF16 存在性）
- 日志：pytest 输出 `5 passed, 1 warning in 25.24s`

## 去重说明
- CLAIMS.jsonl 最近 60 条：m37255（T08-flop-accounting-audit）已做审计+修正版（分支 agent/m37255，未合入 main）；本单是「修正落地」，非重复审计。
- 仓内近 30 条提交：`t08_perf_regression_micro.py` 自 m37221 后未再改动（仍含 1834 常数）。
- 未合并 PR：无相关 PR（m37255 分支无 PR）。
- 本单增量：独立复算脚本 + 修正版基准 + 5 项回归测试 + 证据 JSON（4 个新文件）。

## 资源消耗
- 墙钟：~40 min（含读板/去重/登记/实现/验证/报告）
- 工具调用：~30 次
- 远端作业：0（纯容器）
- 报告：已 POST /tensor/reports（id 40882）

## 未完成项
- 无。修正版与 m37255 分支的 corrected_micro 一致（1261/cell），但以独立文件落地。
- 完成度：已实测（容器内跑通全部命令与测试）。执行者不得自批，写「待独立复核」。
