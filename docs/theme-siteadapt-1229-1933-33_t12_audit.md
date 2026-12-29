# T12 thread-scaling report contract audit

- Overall: **PASS**
- Report SHA-256: `2f33224e84ad0f8d78fe2e25ecac00b3750c91833c75ab4a2ef54459efc497ef`
- Baseline: **PASS**
- Mutations caught: **50/50**
- Mutations survived: **0**
- Audit crashes: **0**
- Legacy false passes: **43** (expected 43; minimum 12)
- Legacy probe: **PASS**

## Independently recomputed baseline metrics

| Metric | Value |
|---|---:|
| Workloads | 4 |
| Rows | 8 |
| Raw samples | 24 |
| Recomputed values | 44 |
| Maximum relative error | 0.000e+00 |
| Minimum sequential duration (s) | 0.399896 |

## Mutation results

| Mutation | Strict | Legacy | Expected legacy accept |
|---|---|---|---:|
| `samples_value_changed` | INVALID | ACCEPT | True |
| `samples_empty` | INVALID | ACCEPT | True |
| `samples_extra` | INVALID | ACCEPT | True |
| `samples_negative` | INVALID | ACCEPT | True |
| `samples_nan` | INVALID | ACCEPT | True |
| `samples_inf` | INVALID | ACCEPT | True |
| `median_summary_changed` | INVALID | ACCEPT | True |
| `min_summary_changed` | INVALID | ACCEPT | True |
| `max_summary_changed` | INVALID | ACCEPT | True |
| `recommended_threads_wrong` | INVALID | ACCEPT | True |
| `best_median_wrong` | INVALID | ACCEPT | True |
| `full_core_threads_wrong` | INVALID | ACCEPT | True |
| `full_core_median_wrong` | INVALID | ACCEPT | True |
| `penalty_ratio_wrong` | INVALID | ACCEPT | True |
| `zero_timing` | INVALID | ACCEPT | True |
| `duplicate_threads` | INVALID | ACCEPT | True |
| `zero_thread` | INVALID | ACCEPT | True |
| `row_thread_duplicate` | INVALID | ACCEPT | True |
| `row_thread_unknown` | INVALID | ACCEPT | True |
| `missing_workload` | INVALID | ACCEPT | True |
| `duplicate_workload` | INVALID | ACCEPT | True |
| `shape_substituted` | INVALID | ACCEPT | True |
| `grid_substituted` | INVALID | ACCEPT | True |
| `cells_wrong` | INVALID | ACCEPT | True |
| `repeats_wrong` | INVALID | ACCEPT | True |
| `seed_bool` | INVALID | ACCEPT | True |
| `git_sha_bad` | INVALID | ACCEPT | True |
| `machine_class_bad` | INVALID | ACCEPT | True |
| `timestamp_naive` | INVALID | ACCEPT | True |
| `duration_negative` | INVALID | ACCEPT | True |
| `extra_top_key` | INVALID | ACCEPT | True |
| `missing_samples_key` | INVALID | ACCEPT | True |
| `extra_row_key` | INVALID | ACCEPT | True |
| `extra_recommended_key` | INVALID | ACCEPT | True |
| `row_order_swapped` | INVALID | ACCEPT | True |
| `full_core_threads_unknown` | INVALID | ACCEPT | True |
| `best_median_nan` | INVALID | ACCEPT | True |
| `ratio_below_one` | INVALID | REJECT | False |
| `ratio_nan` | INVALID | REJECT | False |
| `warmup_negative` | INVALID | REJECT | False |
| `threads_bool` | INVALID | REJECT | False |
| `missing_row` | INVALID | REJECT | False |
| `median_nan` | INVALID | REJECT | False |
| `recommended_threads_unknown` | INVALID | REJECT | False |
| `samples_string` | INVALID | ACCEPT | True |
| `missing_generated_at` | INVALID | ACCEPT | True |
| `duration_nan` | INVALID | ACCEPT | True |
| `duration_too_small` | INVALID | ACCEPT | True |
| `extra_workload` | INVALID | ACCEPT | True |
| `missing_best_median_key` | INVALID | ACCEPT | True |

## Interpretation limits

The audit establishes internal report consistency only. It does not establish that a thread count is optimal on another machine, that the benchmark was CPU-affinity bound, or that a performance difference is statistically significant.
