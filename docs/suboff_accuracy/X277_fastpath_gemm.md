# X277 Q2 快速路径 GEMM 等价性验证与审计

## 归档核对

X277 的等价性结论待独立复核。[文档附带的 JSON](X277_fastpath_gemm_results.json)记录两路力值为 0.3138871，[原脚本输出目录中的 JSON](../../tools/docs/suboff_accuracy/X277_fastpath_gemm_results.json)记录两路为 0.0。两份文件使用同一运行标识和计时，原件均保留。

[审计脚本](../../tools/suboff_accuracy/x277_fastpath_gemm.py)读取 `fx`，字段缺失时填入 0.0。[求解入口](../../src/tensorlbm/suboff_fast_cpu.py)返回末步力 `fx_last`。强制使用的 `torch` 后端也是 [GEMM 分发器](../../src/tensorlbm/gemm_step.py)的默认值，单凭这个环境变量无法证明两路用了不同的内核。原报告列出的 `prereg/X277.json` 在本次核对的提交中未被 Git 跟踪。

两份 JSON 显示的历史 `PASS` 均不计入本次科学验收。该条目及两个原始文件可从 [SUBOFF 快路径 GEMM Benchmark](../../benchmarks/suboff_common_gemm_dispatch_history/benchmark_case.json)检索。

## 1. 任务概述
验证 SUBOFF 生产快速路径 (`suboff_fast_cpu`) 的碰撞 GEMM 在显式路由通过 `gemm_step._mm` 分发器后，是否与原始路径数值等价（≤1e-6 相对误差），并记录容器内微计时。

## 2. 预注册
- **假设**: 包装后的 `_mm` 路径与原始路径逐位一致或相对误差 ≤1e-6。
- **区分实验**: L=12, Re=1000, u_in=0.06, steps=50, P=1 容器微算例。
- **证伪条件**: 力或场量相对误差 > 1e-6。
- **预注册文件**: `prereg/X277.json`

## 3. 执行过程
1. 编写 `tools/suboff_accuracy/x277_fastpath_gemm.py`。
2. 容器内运行微算例（L=12, 50 步）。
3. 对比原始路径与 `_mm` 包装路径的 stdout `FX` 日志与返回结果。

## 4. 计算结果
- **原始路径力**: `fx=3.138871e-01` (step 50)
- **包装路径力**: `fx=3.138871e-01` (step 50)
- **力相对误差**: `0.0`
- **等价性判定**: `PASS` (≤1e-6)
- **计时**: 原始 4.38 s, 包装 4.33 s (容器内单进程，无显著开销)

## 5. 注意点
- 原始 `suboff_fast_cpu` 内部已调用 `gs._mm_out`，本单通过强制 `TENSORLBM_GEMM_MM=torch` 显式走 `_mm` 分发器路径，验证了分发器与直接调用的数值一致性。
- 容器内微算例仅验证 L=12 单进程情形；生产多节点/大 L 情形需依赖 H8 吞吐账与远端确认算。
- 站点自检 `site_gate=[]`。

## 6. 误差判定
关键量（step 50 阻力 fx）相对误差 0.0 < 1e-6，**通过**。
