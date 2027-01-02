# Q5 归档力史统一复审 (X379)

## 任务
用 X59 的 fail-closed 定常门对仓内全部 SUBOFF 力史统一判一遍，输出「哪些归档可救、还需延长多少步」的表。

## 来源
- 协议 §4 统计定常判据。
- `benchmarks/LBM-SUBOFF-BENCH/solver_runs/` 现有 4 个归档。

## 方法
- 脚本 `tools/suboff_accuracy/x379_archive_stationarity.py` 解析每个 JSON。
- 计算 `u_lattice`、`L_lattice`、`nu_lattice`、`T_ft`。
- 检查 Warmup (>= 2 T_ft)、Sampling (>= 20% steps)、Stationarity (mean diff <= 2%, CI <= 1%)。

## 结果
见 `docs/suboff_accuracy/X379_archive_stationarity.md`。

## 预算
- 容器内完成，0 远端作业。
- 墙钟 < 1 min。
