# SME FP64 分块/绑定变体计时输出见证门

## 1. 案例介绍

本单针对 `benchmarks/theme-siteadapt-1229-2143-27_sme_f64_variants.py` 的分块 GEMM 与 CPU 亲和性变体。该变体用于 SME FP64 GEMM 后端选型，服务 SUBOFF 生产快速路径的墙上时间与有效工程产出证据。物理背景是 D3Q19 碰撞步中的 19×19、27×19 等 FP64 小矩阵乘法；本单不求解新的物理场，只审计计时证据是否对应每次真实输出写入。

- 任务：修复 SME FP64 分块/绑定变体基准只验首次输出、不验每次 timed call 写输出的假性能漏洞：18/18 写停故障旧码假接受，修复后 18/18 拒绝且 9/9 合法控件接受
- 验收：旧 _measure 对 9 形状×块组合×2 故障位置共 18/18 no-write 故障假接受；修复后 18/18 在写出报告前拒绝且 9/9 合法控件接受；canonical run_smoke 保持 9 行、最大相对误差≤1e-12、亲和性恢复；新增 pytest≥20 passed；一键 --check rc=0；全部新增/修改文件 site_gate=[]；0 远端作业
- scenario：`infra-for:suboff`
- serves：pending-card: SUBOFF 生产算例墙上时间与有效工程产出（验证通过轮次/核时）——确保分块/线程/绑定变体的每次计时调用都真实写出并保持 FP64 数值一致性，防止 no-write 路由产生虚假 GFLOP/s 进入生产快速路径选型

## 2. 方法

1. 固定 3 个形状 `(19,19,257)`、`(27,19,257)`、`(64,64,64)` 与 3 个分块 `(8,8,32)`、`(16,16,64)`、`(32,32,128)`，共 9 个组合。
2. 每个组合先做一次真实 parity 调用，再注入“后续调用停止写输出”的故障；分别在第一次 warmup 与第一次 timed call 触发，共 18 个故障。
3. 修复后的 `_measure` 在每次 warmup/timed call 前把输出缓冲置为 NaN；调用结束后在计时区间外检查有限性与相对最大误差 `≤1e-12`。因此旧缓冲中残留的正确结果不再能产生虚假正 GFLOP/s。
4. 同一探针跑 9 个合法写控件，并复跑 canonical `run_smoke` 的 9 行数值、计时与亲和性恢复契约。

## 3. 计算结果

| 指标 | 修复前前缀 | 修复后 |
|---|---:|---:|
| no-write 故障数 | 18 | 18 |
| 拒绝故障数 | 0 | 18 |
| 假接受数 | 18 | 0 |
| 合法控件通过数 | 9/9 | 9/9 |
| canonical 行数 | — | 9 |
| canonical 最大相对误差 | — | 6.086611834002952e-16 |
| canonical 亲和性恢复 | — | True |

原始数值分别见 `docs/theme-siteadapt-1230-1647-90_prefix_evidence.json`、`docs/theme-siteadapt-1230-1647-90_fixed_evidence.json` 与 `docs/theme-siteadapt-1230-1647-90_canonical_smoke.json`。探针明确标记 `is_performance_measurement=false`，其 GFLOP/s 仅用于证明旧门会接受虚假正吞吐。

## 4. 结果图

本单是基准证据门缺陷修复，不产生物理场云图或物理解答曲线；按报告规则，此处不强行配图。结果以 18 个故障、9 个合法控件和 9 行 canonical 数值表呈现。

## 5. 注意点

- 旧 `_measure` 只调用函数并记录时间，不检查输出缓冲；no-write 故障因此保留首次 parity 的正确有限结果。
- 新门把 NaN 注入和一致性检查放在计时区间外，避免把验证开销混入吞吐分子。
- 本单只覆盖分块/亲和性变体；主 FP64/BF16 基准此前已有独立 witness，本单没有重复修改主基准。
- 微型 smoke 的计时只用于证明门的行为，不作为跨节点性能结论。

## 6. 误差判定与参考资格

本单没有实验值或工程参考值，故“是否 <3%”不适用；不能据此宣称 SUBOFF 阻力精度达到工程指标。可判定的数值契约是：canonical 9 行最大相对误差 6.086611834002952e-16 ≤ 1e-12，且 18/18 故障被拒绝、9/9 合法控件接受。参考资格为仓内 FP64 `torch.mm` whole-matrix 结果，仅用于计时器数值一致性，不是工程验收参考。

## 7. 命令与退出码

| 名称 | 命令 | rc |
|---|---|---:|
| `targeted_regression` | `python3 -m pytest -q tests/test_theme-siteadapt-1230-1647-90_sme_variant_output_witness.py tests/test_theme-siteadapt-1229-2143-27_sme_f64_variants.py tests/test_theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.py tests/test_theme-siteadapt-1230-0126-67_sme_timing_contract.py tests/test_theme-siteadapt-1230-1202-59_sme_fallback_contract.py` | 0 |
| `fixed_probe` | `python3 benchmarks/theme-siteadapt-1230-1647-90_sme_variant_output_witness.py --output docs/theme-siteadapt-1230-1647-90_fixed_evidence.json --markdown docs/theme-siteadapt-1230-1647-90_fixed_evidence.md` | 0 |
| `fixed_check` | `python3 benchmarks/theme-siteadapt-1230-1647-90_sme_variant_output_witness.py --check docs/theme-siteadapt-1230-1647-90_fixed_evidence.json` | 0 |
| `prefix_check` | `python3 benchmarks/theme-siteadapt-1230-1647-90_sme_variant_output_witness.py --check docs/theme-siteadapt-1230-1647-90_prefix_evidence.json` | 0 |
| `canonical_smoke` | `python3 benchmarks/theme-siteadapt-1229-2143-27_sme_f64_variants.py --output docs/theme-siteadapt-1230-1647-90_canonical_smoke.json --markdown docs/theme-siteadapt-1230-1647-90_canonical_smoke.md --repeats 3 --warmup 1 --threads 1 --leaf portable` | 0 |
| `canonical_check` | `python3 benchmarks/theme-siteadapt-1229-2143-27_sme_f64_variants.py --check docs/theme-siteadapt-1230-1647-90_canonical_smoke.json` | 0 |

pytest 汇总：270 passed，0 failed，0 skipped；见 `docs/theme-siteadapt-1230-1647-90_test_evidence.json`。

## 8. 去重、资源与未完成项

- 去重：检查 CLAIMS 最近 60 条、仓内近 30 条提交、GitHub open PR（#4400、#4329）及相关文件历史。既有工作已修复主 FP64/BF16 基准，但未覆盖本变体 `_measure`；本单增量明确。
- 资源：墙钟约 586 s；工具调用 74 次；远端作业 0；GPU 0。
- 完成度：已实测（容器微型 smoke 与 pytest）；待独立复核。
- 未完成：未做远端 SME 性能测量；未做 SUBOFF 工程精度验收；未修改预注册标准。
