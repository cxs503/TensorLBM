# X65：X02 文献对照表完备性与语义对抗审计

**DONE —** 复现 X02 的 26 条指针绑定；扫描 439 个 JSON，发现 67 条未覆盖的 SUBOFF result-like 系数指针（19 个文件）；X65 拒绝 24/24 类预声明变异。

状态：**待独立复核**。本单不运行求解器，不产生新的物理 C_T。

## 1. 审计对象与独立性限制

- 对象：`docs/suboff_accuracy/X02_literature_table.json` 及其生成器。
- 独立性限制：同一执行者完成实现与运行；没有第二模型或外部复核。
- 扫描只证明显式字段的存在与指针覆盖，不证明每个候选都是有效物理算例。

## 2. 方法

1. 在 `benchmarks/`、`docs/`、`runs/`、`artifacts/` 中递归读取路径或内容含 SUBOFF 的 JSON。
2. 仅接受键名属于显式总系数集合的有限标量；候选键下的时间序列只登记容器，不把每个时间步当汇总行。
3. 将每个候选与 X02 的 `(source.path, source.pointer)` 对账，并区分同文件同数值的重复序列化。
4. 独立复算 X02 的指针、哈希、误差、定常性、可比性、门资格与汇总。
5. 对真实表施加 24 类预声明语义变异，要求 X65 全部拒绝且校验器不崩溃。

## 3. 结果

| 指标 | 数值 |
|---|---:|
| files_scanned | 439 |
| files_parse_failed | 0 |
| scalar_candidates | 1012 |
| series_containers | 326 |
| positive_simulation_candidates | 775 |
| reference_candidates | 188 |
| nonpositive_simulation_candidates | 49 |
| nonfinite_candidates | 0 |
| x02_covered_pointers | 26 |
| omitted_pointers | 738 |
| omitted_source_files | 72 |
| same_file_duplicate_values | 11 |
| primary_result_like_pointers | 67 |
| primary_result_like_files | 19 |

### 3.1 X02 真实表语义校验

- 通过：**True**；发现数：0。
- 结论：已提交的 26 行本身指针、算术与汇总一致；本单没有发现已提交行的语义错误。

### 3.2 两个潜在假放行路径

| 输入 | X02 状态 | failed | missing | 后续门资格 |
|---|---|---:|---:|---|
| 五项均为 NaN | 定常 | 0 | 0 | True |
| 布尔诊断 + warmup=2 | 定常 | 0 | 0 | 未构造 |

X02 的阈值比较对 NaN 返回 false，对布尔值按 0/1 比较，因此两类无效输入都能得到“定常”。

### 3.3 X02 原校验器对照

- X02 `--check` 拒绝 24/24 个变异工件；未发现精确工件校验绕过。
- 该对照不替代语义校验：`--check` 只比较重新生成的工件文本。

### 3.4 X65 语义变异审计

- 预声明变异：24；拒绝：24；建立错误：0；校验器异常：0。

| mutation | rejected | finding checks |
|---|---|---|
| duplicate_row_id | True | hazards.discrepancy_rows, rows.row_id_unique, summary.closest_comparable, summary.closest_primary |
| missing_row | True | summary.value |
| extra_row | True | rows.row_id_unique, summary.value |
| ct_without_error_update | True | hazards.discrepancy_arithmetic, hazards.discrepancy_values, rows.provenance_value, rows.rel_err, rows.source_value, summary.closest_primary |
| rel_err_drift | True | rows.rel_err, summary.closest_primary |
| within_flag | True | rows.within5, summary.value |
| stationarity_status | True | rows.stationarity_status, summary.closest_primary, summary.value |
| failed_checks_cleared | True | rows.stationarity_failed |
| missing_checks_cleared | True | rows.stationarity_missing |
| comparable_flag | True | rows.comparable, summary.closest_primary, summary.value |
| comparability_reasons_cleared | True | rows.comparability_reasons |
| gate_eligible_true | True | rows.gate_eligible, summary.value |
| summary_count | True | summary.value |
| closest_row | True | summary.closest_comparable |
| source_hash | True | sources.hash |
| source_pointer | True | rows.source_pointer |
| source_path_traversal | True | rows.source_path, sources.coverage, summary.value |
| provenance_pointer | True | rows.provenance_pointer |
| gate_reference | True | reference.gate_ct |
| anchor_ct | True | reference.anchor_value, reference.p1_ct, reference.p1_delta |
| string_boolean | True | rows.gate_eligible, rows.gate_eligible_type |
| nan_ct | True | hazards.discrepancy_arithmetic, hazards.discrepancy_values, json.finite, rows.ct, rows.provenance_value, rows.source_value, summary.closest_primary |
| nan_stationarity | True | json.finite, rows.stationarity_finite, rows.stationarity_missing, rows.stationarity_status, summary.closest_primary, summary.value |
| boolean_stationarity | True | rows.stationarity_finite, rows.stationarity_missing, rows.stationarity_status, summary.closest_primary, summary.value |

## 4. 高优先级遗漏样本

以下只列 SUBOFF 命名且文件名以 `result` 开头的未覆盖文件；数值仍须物理复核。

| 文件 | 候选指针数 |
|---|---:|
| benchmarks/anchors/evidence/suboff_w30/inputs/result.json | 3 |
| benchmarks/verified/suboff_re1000/result.json | 1 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/matched_re120_u0.050/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/matched_re120_u0.060/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/matched_re120_u0.070/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/matched_u_0.050/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/matched_u_0.065/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/matched_u_0.080/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/replay_tau_0.50036/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/replay_tau_1.00000/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/replay_tau_1.50000/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_arms/replay_tau_4.00000/result.json | 4 |
| benchmarks/verified/suboff_sail_resistance/amr_resladder_arms/L128/result.json | 5 |
| benchmarks/verified/suboff_sail_resistance/amr_resladder_arms/L160/result.json | 5 |
| benchmarks/verified/suboff_sail_resistance/amr_resladder_arms/L64/result.json | 3 |
| benchmarks/verified/suboff_sail_resistance/amr_resladder_arms/L96/result.json | 5 |
| benchmarks/verified/suboff_sail_resistance/result.json | 3 |
| benchmarks/verified/suboff_sail_resistance/tau_ladder_cpu_staging/tau_C/result_L16.json | 1 |
| benchmarks/verified/suboff_sail_resistance/tau_ladder_cpu_staging/tau_E/result_L16.json | 1 |

## 5. 误差判定与适用范围

- 本单不产生新的 C_T，因此没有“是否 <3%”的新物理解答。
- X02 已提交表的主锚结论仍为：0 条过门；最近可比主值相对误差 2700.443345688%，未定常。
- 原始遗漏计数包含派生审计、汇总和重复序列化；不得把 738 个指针直接解释为 738 个独立有效算例。
- 只报告总系数；不使用压差/摩擦分解作为判据。

## 6. 夸大声明边界、处置与未做项

**处置：请求改进。** 先修复 X02 的非有限/布尔定常输入，再将 X02 明确标为 curated subset 或扩展其指针语料。

### 6.1 不得夸大的声明

- The 738 omitted pointers are not that many valid independent simulations; many are derived summaries or duplicate serializations.
- X02 --check rejected 24/24 mutated artifacts; no exact-artifact checker bypass was found.
- The committed 26 X02 rows are pointer-bound and internally consistent; no new physical C_T accuracy claim is made.

### 6.2 未执行检查

- No remote compute, GPU job, solver step, grid refinement, or time-convergence study.
- No primary-source re-transcription and no independent physical validation of omitted candidates.
- No second-model review; disposition remains pending independent review.

## 7. 复现

```bash
python tools/suboff_accuracy/x65_x02_completeness_audit.py --check
pytest -q tools/suboff_accuracy/x65_test_x02_completeness_audit.py
```

证据：`docs/suboff_accuracy/X65_x02_completeness_audit.json`；本报告为同源渲染。
