# T08 micro benchmark independent audit

- Overall: **PASS**
- Report SHA256: `dc403eee54a9295fbe02b45ea3ed8cc4928ef3d1fb1687c3f97f0865d0cc20e9`
- Baseline status: **PASS**
- Rows: 18
- Available routes: 12
- Duration (s): 0.06533319130539894
- Max FP64 relative error: 5.4486570600446575e-17
- Max BF16 relative error: 0.002769489074125886

## Mutation probes

| Mutation | Expected | Observed | Caught |
|---|---:|---:|---:|
| missing_row | INVALID | INVALID | True |
| duplicate_route | INVALID | INVALID | True |
| route_order_drift | INVALID | INVALID | True |
| order_index_drift | INVALID | INVALID | True |
| shape_drift | INVALID | INVALID | True |
| dtype_drift | INVALID | INVALID | True |
| tolerance_drift | INVALID | INVALID | True |
| samples_length_drift | INVALID | INVALID | True |
| min_timing_drift | INVALID | INVALID | True |
| median_timing_drift | INVALID | INVALID | True |
| gflops_drift | INVALID | INVALID | True |
| control_ratio_drift | INVALID | INVALID | True |
| control_speedup_drift | INVALID | INVALID | True |
| summary_count_drift | INVALID | INVALID | True |
| summary_max_error_drift | INVALID | INVALID | True |
| extra_top_level_key | INVALID | INVALID | True |
| nonfinite_timing | INVALID | INVALID | True |
| within_tolerance_drift | INVALID | INVALID | True |
| control_identity_drift | INVALID | INVALID | True |
| repeats_drift | INVALID | INVALID | True |
| machine_class_drift | INVALID | INVALID | True |
| error_over_gate | FAIL | FAIL | True |
| duration_over_budget | FAIL | FAIL | True |

Caught 23/23 predeclared mutations; survived 0.

The audit reconstructs the expected 18-row route matrix and independently recomputes timing summaries, GFLOPs, control ratios, and report summary fields.

## Reproduce

```bash
python tools/theme_siteadapt_1229_1733_34_t08_audit.py \
  --report docs/theme-siteadapt-1229-1733-34_t08_baseline.json \
  --out docs/theme-siteadapt-1229-1733-34_t08_audit.json \
  --markdown docs/theme-siteadapt-1229-1733-34_t08_audit.md
```
