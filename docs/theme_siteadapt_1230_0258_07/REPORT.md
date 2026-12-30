# DONE — implementation complete, pending independent verification — GEMM evidence gate rejects 34/34 mutations

## 1. 案例介绍

本单是 `infra-for:suboff` 的证据链加固任务，不新增物理模型。审计对象是 T10 的 FP64 D3Q19 GEMM 后端一致性证据门；该门保护 SUBOFF 生产快速路径中 GEMM 与 eager 路径的数值等价证据，避免被篡改的阻力/能量历史进入主锚 \(C_T\) 误差预算。

冻结算例：网格 `(nz, ny, nx)=[8, 10, 20]`，20 步，`tau=0.8`，`rho0=1.0`，入口速度 `U=0.08`，软球半径 `r=2.3`，软 epsilon `0.02`，确定性种子 `23`，算术 `float64`。比较 `torch/smallk × split/packed` 与 eager 的逐步 \(C_D\)、动能和末态。

## 2. 方法

采用对抗审查与受控实验设计：先冻结 34 个证据变异，再在修复前运行并保存 `before.json`；随后局部修复校验器并在同一算例上运行 `after.json`。

修复内容：
- 从归档的 \(C_D\) 与动能历史独立重算 `max_abs`、`max_rel`、`argmax_rel_step_1based`，不再信任报告摘要。
- 精确校验 small-K 探针形状、指标定义、来源文件键、后端合同键、路径/比较对象键。
- 校验末态 SHA-256 与零/非零误差指标之间可证明的一致性。
- 保留原有非有限、阈值、后端来源、回退、来源哈希等 fail-closed 检查。

## 3. 计算结果

| 阶段 | 变异数 | 假接受 | 拒绝 |
|---|---:|---:|---:|
| 修复前 | 34 | 14 | 20 |
| 修复后 | 34 | 0 | 34 |

修复前被假接受的 14 类：cd_history_perturbed, energy_history_perturbed, cross_backend_cd_history_perturbed, smallk_probe_shape_changed, metric_definition_changed, extra_source_key, argmax_step_changed, history_max_abs_changed, cross_backend_hash_changed_with_zero_metric, equal_hash_with_nonzero_final_metric, extra_backend_contract_key, extra_smallk_probe_call_key, extra_path_key, extra_comparison_key。

数值等价结果（原样取自 `results.json`）：

| Backend | Form | max rel \(C_D\) vs eager | max rel energy vs eager | max rel final state vs eager |
|---|---|---:|---:|---:|
| torch | split | 1.4424701048639337e-15 | 1.9888901013975314e-16 | 5.698271983627333e-15 |
| torch | packed | 1.2589587108650995e-15 | 2.2093420686107175e-16 | 5.698271983627333e-15 |
| smallk | split | 1.4424701048639337e-15 | 1.9888901013975314e-16 | 5.698271983627333e-15 |
| smallk | packed | 1.2589587108650995e-15 | 2.2093420686107175e-16 | 5.698271983627333e-15 |

跨后端最大相对差为 `0`；对 eager 的最大相对差为 `5.698271983627333e-15`。small-K 分发计数为 `100` 次尝试、`100` 次内核返回、`0` 次回退。

## 4. 结果图

本单是证据校验器对抗审计，不产生速度/压力场，也不提出物理性能结论，因此无场量云图或物理解析对比曲线。结果以 `before.json`、`after.json`、`results.json` 和变异明细表呈现。

## 5. 注意点

- 归档证据不包含末态原始种群，因此末态定量误差不能由校验器独立重算；本单只加固哈希与误差指标的一致性，明确保留该限制。
- 修复前归档 `results.json` 因实现文件演进而存在来源哈希不匹配；本单已用当前实现重新生成，未修改数值阈值。
- 本单不申请远端算力，不声称大网格性能、物理 \(C_T\) 精度或工程可用性。
- 执行者与原始实现共享上下文，本报告是开发侧自审，不等同异模型独立验收。

## 6. 误差判定

| 关键量 | 参考资格 | 结果 | 是否 <3% |
|---|---|---:|---|
| GEMM/eager 数值等价 | 参考=eager 实现，仅数值口径 | max rel `5.698271983627333e-15` | 是（仅数值等价口径） |
| smallk/torch 跨后端 | 参考=torch 后端，仅数值口径 | max rel `0` | 是（仅数值口径） |
| 证据变异拒绝 | 预声明 34 类反例 | 34/34 拒绝 | 不适用 |
| SUBOFF 物理 \(C_T\) vs 实验 | 本单未做物理算例 | 未测 | 不适用，声明原因：无实验基准 |

结论：实现完成，待独立复核。涉及船舶工程的结论不替代专业审查与签审。

## 7. 命令与测试证据

- `PYTHONPATH=src python benchmarks/theme_siteadapt_1230_0258_07_gemm_evidence_audit.py --out docs/theme_siteadapt_1230_0258_07/before.json --threads 1`：退出码 0；修复前 14 类假接受。
- `PYTHONPATH=src python benchmarks/theme_siteadapt_1230_0258_07_gemm_evidence_audit.py --out docs/theme_siteadapt_1230_0258_07/after.json --threads 1`：退出码 0；34/34 拒绝。
- `PYTHONPATH=src python benchmarks/theme_siteadapt_1230_0003_31_gemm_backend_consistency.py --out docs/theme_siteadapt_1230_0003_31/results.json --threads 1`：退出码 0。
- `PYTHONPATH=src python benchmarks/theme_siteadapt_1230_0003_31_gemm_backend_consistency.py --check docs/theme_siteadapt_1230_0003_31/results.json`：退出码 0。
- `PYTHONPATH=src python benchmarks/theme_siteadapt_1230_0258_07_gemm_evidence_audit.py --check docs/theme_siteadapt_1230_0258_07/after.json`：退出码 0。
- `PYTHONPATH=src python -m pytest -q tests/test_theme_siteadapt_1230_0003_31_gemm_backend_consistency.py tests/test_theme_siteadapt_1230_0258_07_gemm_evidence_audit.py`：退出码 0，88 passed，1 warning；原文见 `pytest.txt`。
- 全部新增/修改文件 `site_gate=[]`；`git diff --check` 退出码 0。

## 8. 去重、资源与未完成项

去重：已查 CLAIMS 最近 60 条并检索相关关键词、仓内最近 30 条提交、未合并 PR；最近相关工作为 T10 证据门实现、出口历史合同与 GEMM AD 精度合同。本单增量是证据校验器对抗审计与修复，不重复数值算例。

资源：墙钟约 5 分钟（登记至报告生成），工具调用约 70 次；远端作业 0。完成度：容器内已实测；远端/物理/独立验收未做。未完成项：异模型独立复核、末态原始种群独立重算、大网格与物理 \(C_T\) 验证。
