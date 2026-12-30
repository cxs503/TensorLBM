# DONE — SME benchmarks reject 18/18 timed no-write faults

## 1. 案例介绍

本单针对 TensorLBM 的两个 SME GEMM 应用微基准：FP64 生产快速路径与 BF16/FP32 累加神经几何路径。它们用于 SUBOFF 生产算例的后端选型与墙上时间证据。旧计时循环只在首次探针时比对输出；若路由随后停止写 `out` 但继续返回可用，计时器仍会产生正 GFLOP/s，从而污染“有效工程产出/核时”口径。

参考资格：FP64 以同精度 `torch.mm` 为参考；BF16 路由按现有契约分别以 `torch.mm` 的 BF16 或 FP32 结果为参考。本单只证明计时输出见证与数值等价性，不宣称工程精度验收。

## 2. 方法

1. 在修改前复现 6 类路由 × 3 个故障位置（首次探针后、warmup、timed）共 18 个 no-write 故障；旧计时循环全部假接受。
2. 在两个 benchmark 的 `_measure` 中增加可选输出见证：每次调用前在计时区外将 `out` 置为 NaN，调用后检查有限性与相对误差；NaN 填充和校验均不计入 timed 区间。
3. `run_micro` 为每条路由传入实际 `out`、对应参考和既有容差，不改变 FP64 `1e-12`、BF16 `1e-2`、FP32 `1e-4` 门槛。
4. 运行 18 个故障注入、6 个合法写控件和两个 canonical smoke；一键工具支持 `--check` 严格复核证据 JSON。

## 3. 计算结果

| 项目 | 修改前 | 修改后 |
|---|---:|---:|
| no-write 故障注入 | 18/18 假接受 | 18/18 拒绝 |
| 合法写控件 | — | 6/6 接受 |
| canonical benchmark | — | 2/2 数值门通过 |
| pytest | — | 175 passed, 29 skipped |

| Canonical smoke | 可用行/总行 | 最大相对误差 | 门槛 | 结论 |
|---|---:|---:|---:|---|
| FP64 | 9/12 | 2.303e-17 | 1e-12 | 数值门通过 |
| BF16 | 9/12 | 1.672e-06 | 按路由 1e-2 / 1e-4 | 数值门通过 |

原始数字见 `evidence.json`、`prefix_no_write.json` 与 `pytest.txt`，均由程序生成或原样落盘。

## 4. 结果图

本单是微基准计时契约修复，不存在空间场量、物理解或实验对照曲线，因此不生成场量云图。结果以 18 行故障注入表、6 行合法控件和 canonical smoke 数值表呈现；详见 `evidence.md`。这是纯后端/基准工具任务的无图理由。

## 5. 注意点

- NaN 见证在计时区外执行，但会使每次 timed call 从非有限输出开始；因此本证据对应“带写见证的调用”，不应与未见证的热缓存微基准直接混用。所有路由使用同一协议。
- SME 不可用时路由明确记录为不可用；本单容器中的 29 个跳过项均为硬件/能力相关测试，不能计为通过。
- 修改 FP64 benchmark 源码后，旧 deadline 证据的源码哈希失效；已用当前源码真实重跑 9/9 检查并刷新 `docs/theme-siteadapt-1230-0447-52/results.json`，未放宽旧校验器。
- 未申请远端机时，未使用 GPU；结果待独立复核。

## 6. 误差判定

- FP64 canonical 最大相对误差 2.303e-17，小于既有门槛 1e-12。
- BF16 canonical 最大相对误差 1.672e-06，小于最严格可用路由门槛 1e-4。
- 对“是否 <3%”的明确回答：是，数值等价性偏差均 <3%；但本单没有实验/工程参考，不能据此回答 SUBOFF 阻力等工程误差是否 <3%。

## 7. 复现命令

```bash
PYTHONPATH=$PWD:$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  pytest -q tests/test_theme_siteadapt_1230_1427_22_sme_output_witness.py \
  tests/test_theme-siteadapt-1230-0126-67_sme_timing_contract.py \
  tests/test_theme-siteadapt-1230-1202-59_sme_fallback_contract.py \
  tests/test_theme_siteadapt_1230_0447_52_sme_deadline.py \
  tests/test_sme_bf16_gemm.py tests/test_sme_f64_gemm.py
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1230_1427_22_sme_output_witness.py \
  --check docs/theme-siteadapt-1230-1427-22/evidence.json
```

## 8. 未完成项与独立复核

无远端 SME 硬件实测；29 项硬件相关测试跳过。工程验收与异模型独立复核仍待完成，本单不自我批准工程可用性。
