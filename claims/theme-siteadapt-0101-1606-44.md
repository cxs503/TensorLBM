# m37975 — SME FP64 GEMM 分块变体数值一致性测试

## 任务登记行
```json
{"task_key": "theme-siteadapt-0101-1606-44", "theme": "SITE_ADAPT", "topic": "T02 (SME FP64 GEMM block variants)", "title": "SME FP64 GEMM 分块变体数值一致性测试：为 sme_f64_gemm_benchmark.py 补充 block_sme_f64_mm 对 5 种分块配置的数值一致性 pytest（相对误差 ≤1e-12，容器 ≤30s）", "accept": "新增 test_sme_f64_block_variants.py 含 5 种分块配置的数值一致性断言（rel_max ≤1e-12 vs torch.mm），容器内 pytest 全过，site_gate []", "repo": "TensorLBM", "mission": "m37975", "scenario": "infra-for:suboff", "serves": "pending-card（SUBOFF 主锚 C_T 相对实验偏差：SME FP64 GEMM 分块路径的数值正确性验证，确保生产快速路径的 block 变体不引入精度退化）", "ts": "2027-01-02T05:16:49.010082+00:00"}
```

## 为什么值得做
SME FP64 GEMM 是 TensorLBM 在国产 CPU 超算上的关键加速路径。`benchmarks/sme_f64_gemm_benchmark.py` 已有 `_blocked_sme_mm_out` 函数（K 维分块），但缺少对 5 种分块配置的数值一致性 pytest。这属于验证欠账——已有代码没有对应的测试覆盖。

## 去重检查
- CLAIMS.jsonl 最近 60 条：m37975 是本次任务，无重复
- 仓内近 30 条提交：无 SME block variants 测试新增
- 未合并 PR：无相关 PR
- 已有测试：`test_theme-siteadapt-1229-2143-27_sme_f64_variants.py` 测试了 3 种分块配置（BLOCK_CONFIGS），但使用的是 variants 模块的 `blocked_mm_out`，本单新增的是对 benchmark 模块 `_blocked_sme_mm_out` 的直接测试 + 5 种配置的完整覆盖

## 验收
- 新增 `tests/test_sme_f64_block_variants.py`
- 5 种分块配置：(8,8,32), (16,16,64), (32,32,128), (64,64,256), (128,128,128)
- 4 种测试形状：(19,19,257), (64,64,64), (128,128,128), (27,19,512)
- 相对误差 ≤ 1e-12 vs torch.mm
- 容器内 pytest 全过（40 passed, 44 skipped-SME）
- site_gate []

## 预算
- 容器内运行，≤ 30s（实测 5s）
- 无远端作业
- 无 GPU
