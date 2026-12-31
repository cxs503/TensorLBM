# X305 — 独立对抗审计：已合并的 X52 参考值修复两项交付物

- lane: `X305`（kind=`audit`）
- 审计对象：merged X52 reference-value fix deliveries (artifact fix + AMR BARE_HULL guard proposal)
- 算力声明：求解器步数 0，远端作业 0，GPU 作业 0，节点·小时 0.0
- C_T 口径：not applicable (no C_T computed; static recomputation of stored artifacts)；定常：not applicable (0 solver steps)

## 1 预注册预测与裁决

| 预测 | 裁决 | 关键实测 |
|---|---|---|
| P1 修复件派生误差仍按旧参考 | confirmed | 受影响工件 4/4，最大偏差 509.465 个百分点 |
| P2 修复对消费者不生效 | confirmed | 基准树原工件仍带 AFF-8：4/4；全仓 run 工件带 AFF-8：8；引用修复件目录的文件：1 |
| P3 修复字面量为硬编码舍入值 | confirmed_sign_only | 与最近锚点相对差 2.109e-05（锚点 0.0031420662705313055） |
| P4 路径谓词误判 | partially_confirmed | 合成电池：误判为裸艇 4 条、漏判 1 条；仓内 run 工件误判 0 条 |
| P5 提案守卫与已合并守卫语义分歧 | confirmed | 分歧探针 2 个 |
| P6 AMR 配置缺陷仍存活 | confirmed | validate() 是否检查 ct_reference：False |

### 预注册量级条款对照

| 预测 | 预注册条款 | 实测 | 是否在界内 |
|---|---|---|---|
| P1 S0-A1-G0 | relative delta of order +16.7% (ratio of the two references) | `{"observed_relative_delta": 0.17275699570785585, "reproduction_class": "exact"}` | True |
| P1 S0-A1 | relative delta of order +16.7% (ratio of the two references) | `{"observed_relative_delta": 0.1753173463712352, "reproduction_class": "exact"}` | True |
| P1 S0-A3 | relative delta of order +16.7% (ratio of the two references) | `{"observed_relative_delta": 0.1756896820853162, "reproduction_class": "exact"}` | True |
| P1 S0-A5 | relative delta of order +16.7% (ratio of the two references) | `{"observed_relative_delta": 0.17276095693154292, "reproduction_class": "approximate"}` | True |
| P2 | 4/4 tracked benchmark artifacts still carry the AFF-8 reference | `{"observed": "4/4", "additional_unpredicted": ["development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json", "development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json", "development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json", "development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json"]}` | True |
| P3 | relative difference of the literal vs the repository anchor below 1e-5 | `{"observed_relative_difference": 2.1091385604174275e-05}` | False |
| P4 | >=1 misclassified file in the tracked ct_reference~0.003667 inventory | `{"observed_repository_misclassified": 0, "observed_synthetic_false_positives": 4, "observed_synthetic_false_negatives": 1}` | True |
| P5 | >=1 of 6 pre-declared probe values diverge | `{"observed": "2/6"}` | True |
| P6 | validate() returns None for the bare-hull default configuration | `{"observed": "returns None"}` | True |

## 2 发现（按严重度）

### F1（high）fixed artifacts keep a reference-derived error computed against the old AFF-8 reference

- 证据：`{"artifact": "S0-A1-G0", "stored_reference_error_pct": 2949.0272413706184, "recomputed_against_new_reference_pct": 3458.492327850432, "delta_percentage_points": 509.46508647981364, "numerator": "result.Ct_cv", "n_artifacts_affected": 4}`
- 复现：recompute abs(numerator - ct_reference)/ct_reference*100 from the artifact's own result block
- 影响：any consumer reading reference_error_pct from the fixed copies understates the error by ~14% relative

### F2（medium）the fix is inert for consumers: tracked benchmark artifacts still carry the AFF-8 reference

- 证据：`{"n_contaminated_originals": 4, "consumer_hits": 21, "files_referencing_fixed_output": ["tools/suboff_accuracy/x52_test_ct_reference_fix.py"], "n_run_artifacts_with_aff8_in_result": 8, "uncovered_by_delivered_fix": ["development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json", "development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json", "development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json", "development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json"]}`
- 复现：parse benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json and read result.ct_reference
- 影响：any consumer reading the artifacts' own reference fields compares bare-hull runs against the appended-hull anchor; the benchmark aggregation script documents that it discounts this field, which lowers but does not remove the exposure
- 缓解事实：the benchmark aggregation script states that the runner field is not used and recomputes against the bare-hull reference

### F3（medium）the fix literal is a hard-coded rounded value, not read from the repository anchor

- 证据：`{"fix_literal": 0.003142, "closest_anchor": 0.0031420662705313055, "relative_difference": 2.1091385604174275e-05, "fix_tool_reads_repository_anchor": false}`
- 复现：compare the literal in the fix tool with the transcribed anchor values
- 影响：reference drift is possible if the transcribed anchor is revised; magnitude is far below the 5% gate

### F4（medium）the bare-hull path predicate misclassifies both directions on the pre-declared battery

- 证据：`{"false_positives": ["runs/s0_full_hull_aff8.json", "runs/res0lution_study.json", "runs/case_S08_appendages.json", "runs/aff10_sail.json"], "false_negatives": ["runs/naked_hull_run.json"], "repository_misclassified": [], "structured_hull_type_available": true}`
- 复现：apply the delivered regex to the pre-declared synthetic path battery
- 影响：a full-hull artifact whose path contains 's0'/'aff1' would be silently rewritten; a bare-hull artifact without a marker would be skipped

### F5（medium）the proposed guard (exact equality) diverges from the merged sibling guard (rel_tol=1e-3)

- 证据：`{"divergences": [{"ct_reference": 0.0036670000001, "proposal_rejects": false, "merged_guard_rejects": true}, {"ct_reference": 0.003668, "proposal_rejects": false, "merged_guard_rejects": true}], "probe_table": [{"ct_reference": 0.003667, "current_main_amr_rejects": false, "proposal_rejects": true, "merged_les_guard_rejects": true}, {"ct_reference": 0.0036670000001, "current_main_amr_rejects": false, "proposal_rejects": false, "merged_les_guard_rejects": true}, {"ct_reference": 0.003668, "current_main_amr_rejects": false, "proposal_rejects": false, "merged_les_guard_rejects": true}, {"ct_reference": 0.0036743, "current_main_amr_rejects": false, "proposal_rejects": false, "merged_les_guard_rejects": false}, {"ct_reference": 0.0036633, "current_main_amr_rejects": false, "proposal_rejects": false, "merged_les_guard_rejects": false}, {"ct_reference": 0.003142, "current_main_amr_rejects": fals`
- 复现：evaluate both validate() implementations on the pre-declared probe values
- 影响：near-AFF-8 references pass the proposed AMR guard while the LES guard rejects them

### F6（high）the AMR configuration guard defect is still live on the current source

- 证据：`{"defect_live_default_reference": true, "defect_live_explicit_aff8": true, "amr_validate_mentions_ct_reference": false, "proposal_applies_and_compiles": true}`
- 复现：construct the bare-hull configuration with the dataclass default and call validate()
- 影响：a bare-hull AMR run silently reports its error against the appended-hull anchor (+16.7% reference offset)

## 3 修复件逐条复算

| 工件 | 分子 | 复现类别 | 残差 | 存档误差% | 按新参考重算% | 差(百分点) | 相对差 | 结构一致 |
|---|---|---|---|---|---|---|---|---|
| S0-A1-G0 | result.Ct_cv | exact | 0.000e+00 | 2949.0272 | 3458.4923 | 509.465 | 0.17276 | True |
| S0-A1 | result.Ct_cv | exact | 0.000e+00 | 2031.1755 | 2387.2758 | 356.100 | 0.17532 | True |
| S0-A3 | result.Ct_cv | exact | 0.000e+00 | 1943.2223 | 2284.6264 | 341.404 | 0.17569 | True |
| S0-A5 | result.drag_stationarity.block_means.mean | approximate | 8.548e-04 | 2506.0305 | 2938.9747 | 432.944 | 0.17276 | True |

## 4 守卫探针表

| ct_reference | 现 main AMR 拒绝 | 提案拒绝 | 已合并同类守卫拒绝 |
|---|---|---|---|
| 0.003667 | False | True | True |
| 0.0036670000001 | False | False | True |
| 0.003668 | False | False | True |
| 0.0036743 | False | False | False |
| 0.0036633 | False | False | False |
| 0.003142 | False | False | False |

## 5 突变自检（审计执行器可失败性）

| 突变 | 预期 | 实测 | 符合 |
|---|---|---|---|
| M1_error_recomputed_for_new_reference | `false` | `false` | True |
| M2_fixed_artifact_reference_reverted | `false` | `false` | True |
| M3_original_artifact_corrected | `false` | `false` | True |
| M4_classifier_always_match | `true` | `true` | True |
| M5_classifier_never_match | `true` | `true` | True |
| M6_fix_literal_mutated_to_aff8 | `true` | `true` | True |
| M7_amr_validate_patched_to_reject | `false` | `false` | True |
| M8_proposal_guard_rel_tol_1e-3 | `[]` | `[]` | True |
| M9_proposal_guard_disabled | `true` | `true` | True |
| M10_structural_pollution | `false` | `false` | True |
| M11_duplicate_key_injection | `true` | `true` | True |

## 6 未覆盖的 run 工件

- `development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json`
- `development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json`
- `development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json`
- `development/archived/mission_workspaces/<workspace-id>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json`

## 7 范围、独立性与未运行的检查

- 全部结论来自容器内静态复算：0 求解器步、0 远端作业、0 GPU；未重跑任何基准算例。
- 提案守卫的判定直接调用被审交付物自带的 `validate_fixed`（而非本单重写），已合并同类守卫的判定直接调用其 `validate()`；两者均为实测而非推断。
- 分子识别：3 个工件的存档误差由 `result.Ct_cv` 精确复现（残差 0），1 个工件由 `drag_stationarity.block_means` 均值近似复现（残差见上表），该工件的存档误差在其摘要字段下不能精确复现，属修复前既有的不一致。
- 未运行：未验证基准脚本在修复件上重跑后的报告一致性；未做消费者侧集成测试；未对归档副本做同型修复（超出审计范围）。
- 处置建议（不代替独立验收）：修复件需同步重算参考派生量或显式作废该字段；守卫需落到源码并采用与同类守卫一致的相对容差语义；归档副本需同型处理或显式排除。

