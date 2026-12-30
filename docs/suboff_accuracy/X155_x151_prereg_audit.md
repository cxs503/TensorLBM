# X155 — independent audit of X151 preregistration and evidence provenance

**Disposition: REQUEST_CHANGES.** X151 `--check` exits 0 although its preregistration is an unrelated Q1 budget hypothesis. The six key numeric arms reproduce, but the evidence is not admissibly preregistered.

## Scope and method

The audit freezes the X151 payload, preregistration, tool, tests, and report receipt; independently reruns L=20/30 TI=0, TI=5%, and phase-reversed arms; recomputes tail comparisons from raw C_T series; and applies 12 predeclared evidence mutations plus four schema-level controls.

## Preregistration defect

- X151 prereg lane/kind: `X151` / `hypothesis`.
- Hypothesis prefix: `Q1 确认算预算表（H8 车道补充，主题板未解决问题 Q1，纯容器计算）：(P1) 协议§4 定常三件下最小有效确认算总长 = 2 FTT 热身 + 8 FTT`.
- Inlet-semantic token hits: `0/6`.
- Shared-registry observation available: `True`.
- X151 `--check` exit code: `0`.

## Independent numeric reproduction

| L | variant | C_T | max abs delta vs archive | stationary | wall s |
|---:|:---|---:|---:|:---|---:|
| 20 | ti0 | 0.270786451428 | 0 | 未定常 | 12.448 |
| 20 | ti5 | 0.283009291292 | 0 | 未定常 | 12.944 |
| 20 | ti5_phase_reversed | 0.27548461711 | 0 | 未定常 | 12.893 |
| 30 | ti0 | 0.0673422899192 | 0 | 未定常 | 32.790 |
| 30 | ti5 | 0.0688996882253 | 0 | 未定常 | 32.474 |
| 30 | ti5_phase_reversed | 0.0659542634055 | 0 | 未定常 | 33.502 |

- Maximum absolute C_T-series difference versus archive: **0**.
- Independently recomputed maximum tail absolute difference: **35.4122455799%**.
- All six reruns non-stationary: **True**.

## Mutation results

| mutation | X151 accepts | X155 strict accepts | strict reasons |
|:---|:---:|:---:|:---|
| M01_unrelated_budget_prereg_actual | True | False | prereg_is_unrelated_budget_hypothesis; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched |
| M02_wrong_lane_with_updated_hash | True | False | embedded_prereg_lane_mismatch; prereg_is_unrelated_budget_hypothesis; prereg_lane_mismatch; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched |
| M03_postrun_prereg_with_updated_hash | True | False | embedded_prereg_created_at_mismatch; prereg_is_unrelated_budget_hypothesis; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched; run_before_prereg:x151_L20_ti0; run_before_prereg:x151_L20_ti0_repeat; run_before_prereg:x151_L20_ti1; run_before_prereg:x151_L20_ti5; run_before_prereg:x151_L20_ti5_phase_reversed; run_before_prereg:x151_L30_ti0; run_before_prereg:x151_L30_ti0_repeat; run_before_prereg:x151_L30_ti1; run_before_prereg:x151_L30_ti5; run_before_prereg:x151_L30_ti5_phase_reversed |
| M04_minimal_prereg_missing_contract_fields | True | False | prereg_missing_distinguishing_experiment; prereg_missing_falsification_condition; prereg_missing_planned_runs; prereg_missing_predicted_magnitude; prereg_missing_predicted_sign; prereg_semantic_tokens_missing_80 步; report_binding_missing_or_mismatched |
| M05_missing_run_source_commit | True | False | prereg_is_unrelated_budget_hypothesis; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched; source_commit_mismatch:x151_L20_ti0 |
| M06_fabricated_run_source_commit | True | False | prereg_is_unrelated_budget_hypothesis; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched; source_commit_mismatch:x151_L20_ti0 |
| M07_naive_run_timestamp | True | False | prereg_is_unrelated_budget_hypothesis; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched; run_date_not_utc:x151_L20_ti0 |
| M08_absent_report_binding | True | False | prereg_is_unrelated_budget_hypothesis; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched |
| M09_false_report_id | True | False | prereg_is_unrelated_budget_hypothesis; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched |
| M10_ignored_nonfinite_field | True | False | nonfinite_value; prereg_is_unrelated_budget_hypothesis; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched |
| M11_duplicate_schema_key | True | False | strict_json_loader:ValueError:duplicate JSON key: schema |
| M12_symlink_prereg_outside_repository | True | False | prereg_is_unrelated_budget_hypothesis; prereg_path_is_symlink; prereg_semantic_tokens_missing_入口湍流,C_T,TI=5%,phase,80 步,L=20; report_binding_missing_or_mismatched |

- X151 false accepts: **12/12**.
- Strict rejections: **12/12**.
- Schema-level controls accepted: **4/4** (synthetic contract controls, not scientific evidence).

## Limits and claim boundary

The rerun uses the same production operator implementation; independence is in execution and arithmetic, not in an independently implemented inlet model. No remote or GPU job was used. No main-anchor C_T accuracy is claimed. The four accepted controls test gate discrimination only and do not repair X151 retroactively.

## Verification

- X151 pytest: 42 passed, 1 warning in 14.38s
- X155 `--check` validates this evidence without rerunning solver steps.
- X155 pytest and strict site-scan receipts: `X155_verification.json`.
- Status: pending independent review.
