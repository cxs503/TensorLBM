# T08 FP64/混合精度吞吐回归表

## 具体任务
为 TensorLBM 新增 CI 友好的 FP64/混合精度 micro 基准测试（≤10s），输出 JSON 结果与对照表，建立性能回归防线。

## 为什么值得做
T08 是 SITE_ADAPT 主题板明确列出的任务。当前缺乏 CI 友好的性能回归测试，GEMM 路径的优化可能导致吞吐下降或数值退化而未被发现。新增 micro 基准可以自动捕获这类回归。

## 去重说明
- 查了 `/root/tp-agent/themes/CLAIMS.jsonl`：T08 未被登记。
- 查了仓内近 30 条提交：无 T08 相关提交。
- 查了未合并 PR：无 T08 相关 PR。

## 验收
- 新增 `tests/test_t08_perf_regression.py`，容器内跑通 ≤10s。
- 输出 `results.json` 包含 FP64 与 BF16 吞吐（GFLOPS 或 steps/s）。
- 与基线（如有）或合理阈值比对。
- `site_gate=[]`。

## 预算
- 容器内微算例（16^3，50 步），墙钟 ≤10s。
- 无远端机时。
