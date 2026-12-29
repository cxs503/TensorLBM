# X87 — X62 报告语义合同对抗审计

## 1 案例与背景

审计对象是 X62 对 X07 派生报告的 fail-closed 语义检查。X62 已用 SHA-256 清单保护输入，但本单追问：当报告与清单哈希同步刷新时，独立检查是否仍能拒绝错误声明。

审计基线提交：`b0d237dd74057e382954d3aff51783642ebe5510`；X62 工具、X07 报告、Markdown 与 X62 清单的 SHA-256 见同名 JSON 的 reviewed_artifacts。

## 2 方法

预声明 26 个单点报告突变，覆盖物理/CFD 验证声明、状态、身份、输入指针、原始值、投影、算术元数据、缩放元数据与额外字段。每个突变只写临时报告并刷新 X62 报告哈希；SP0 与原始证据不变。X87 先执行 X62 锚定检查，再与新鲜 X07 构建做精确语义比对。

## 3 结果

- 基线：X62 ok=True，X87 ok=True。
- X62 假放行：**26/26**。
- X87 拒绝：**26/26**。
- 预声明门全部满足：**True**。

| 突变 | 类别 | X62 假放行 | X87 拒绝 | X87 首个证据 |
|---|---|---:|---:|---|
| physical_validation_true | claim | True | True | fresh-build mismatch: /physical_validation: True != False |
| cfd_validation_true | claim | True | True | fresh-build mismatch: /cfd_validation: True != False |
| status_false_pass | claim | True | True | fresh-build mismatch: /status: 'pointer_audit_passed_no_new_cfd' != 'audit_completed_with_source_rounding_mismatches' |
| schema_relabel | identity | True | True | fresh-build mismatch: /schema: 'tampered-schema' != 'suboff-accuracy-x07-throughput-ledger/v1' |
| source_commit_relabel | identity | True | True | fresh-build mismatch: /source_commit: '0000000000000000000000000000000000000000' != '4c6f2a03bb8100fcb0924c24ce47fe2e69a3839c' |
| stationarity_claim | claim | True | True | fresh-build mismatch: /stationarity: 'stationary' != 'not_applicable_no_solver_run' |
| ct_normalization_claim | claim | True | True | fresh-build mismatch: /ct_normalization: 'wet_surface' != 'not_applicable_no_force_or_resistance_result' |
| interpretation_limits_drop | scope | True | True | fresh-build mismatch: /interpretation_limits: length 0 != 6 |
| inputs_analysis_relabel | input | True | True | fresh-build mismatch: /inputs/analysis: 'tampered.json' != 'docs/suboff_accuracy/SP0_analysis.json' |
| inputs_analysis_hash_relabel | input | True | True | fresh-build mismatch: /inputs/analysis_sha256: '0000000000000000000000000000000000000000000000000000000000000000' != 'b6fdaa167fe9c47e6dd3a8ce70bf65da1c9170ed5359a09218fb6fb1dd3f7723' |
| inputs_scaling_threshold_relabel | input | True | True | fresh-build mismatch: /inputs/scaling_source_delta_threshold: 1.0 != 5e-05 |
| run_id_relabel | record | True | True | fresh-build mismatch: /records/0/run_id: 'tampered-run' != 'benchmark_g1_8threads' |
| measurement_kind_upgrade | record | True | True | fresh-build mismatch: /records/2/measurement_kind: 'measured' != 'extrapolated' |
| raw_value_relabel | raw_check | True | True | fresh-build mismatch: /records/0/raw_checks/0/raw_value: 999 != 1200 |
| cell_steps_claim | projection | True | True | fresh-build mismatch: /records/0/projection/cell_steps_per_s: type float != NoneType |
| arithmetic_threshold_relabel | arithmetic | True | True | fresh-build mismatch: /records/0/arithmetic/threshold: 1.0 != 1e-12 |
| arithmetic_error_claim | arithmetic | True | True | fresh-build mismatch: /records/0/arithmetic/error: type str != NoneType |
| scaling_passed_false | scaling | True | True | fresh-build mismatch: /scaling_groups/0/passed: False != True |
| scaling_name_relabel | scaling | True | True | fresh-build mismatch: /scaling_groups/0/name: 'tampered-scaling' != 'fast_path_l240_slow_batch_1_to_2_nodes' |
| scaling_process_ratio_relabel | scaling | True | True | fresh-build mismatch: /scaling_groups/0/process_ratio: 3.0 != 2.0 |
| scaling_threshold_relabel | scaling | True | True | fresh-build mismatch: /scaling_groups/0/threshold: 1.0 != 5e-05 |
| scaling_absolute_delta_relabel | scaling | True | True | fresh-build mismatch: /scaling_groups/0/absolute_delta/speedup: 0.0 != 4.588401601735015e-05 |
| summary_extra | extra_field | True | True | fresh-build mismatch: /summary/tampered: unexpected field |
| record_extra | extra_field | True | True | fresh-build mismatch: /records/0/tampered: unexpected field |
| top_extra | extra_field | True | True | fresh-build mismatch: /tampered: unexpected field |
| generated_utc_invalid | timestamp | True | True | generated_utc must be a timezone-aware ISO timestamp |

## 4 按严重度排序的发现

- **F1 高**：X62 接受 physical_validation=True、cfd_validation=True、status 假通过、stationarity 与 ct_normalization 声明等 5 个高影响突变。下游可把未做物理/CFD 验证的报告当作已验证证据。
- **F2 高**：X62 接受 source_commit、输入路径/哈希、run_id、measurement_kind、raw_value、cell_steps_per_s、算术与缩放元数据等 16 个突变。来源、测量性质、成本与缩放结论可被静默污染。
- **F3 中**：X62 接受额外字段、interpretation_limits 清空与非法 generated_utc 等 5 个突变，报告 schema 与范围声明可漂移。

## 5 误差判定

本单没有 C_T 实验基准，因此“是否 <3%”不适用。审计判据为：X62 假放行数 >=12、X87 拒绝数 =26、两个基线均通过；实测结果见上。

## 6 已执行检查与未运行项

- 已执行：阅读 X07/X62 源码与测试；基线 X62 37 项独立检查；26 个预声明报告突变；X87 新鲜构建精确比对；34 个 X87 pytest；X07/X62/X87 联合回归。
- 未运行：全仓测试套件、第二执行者/异模型复跑、求解器、远端作业、GPU、C_T/定常性/网格收敛验证。

## 7 独立性、过度声明与适用范围

- 独立性限制：审计与实现共享同一执行者和工作树上下文，没有第二模型或第二执行者独立复现。
- X87 证明的是相对锚定输入的新鲜 X07 构建语义相等，不证明 X07 或其源证据物理正确。
- 无 Git 元数据时，source_commit 只能做格式检查，不能证明提交身份。
- X62 的哈希清单仍能检测未刷新清单的篡改；本单针对的是清单哈希同步刷新后的语义检查。
- 纯静态审计无场量云图；本单未运行求解器。

## 8 复现与处置

```bash
python3 tools/suboff_accuracy/x87_x62_report_audit.py audit
python3 tools/suboff_accuracy/x87_x62_report_audit.py check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x87_test_x62_report_audit.py
```

X62 作为完整报告证据门：**request changes**；作为输入锚定与部分数值检查器：approve with notes。X87 门与证据待独立复核。
