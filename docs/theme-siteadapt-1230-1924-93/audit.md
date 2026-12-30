# T12 witness-aware report audit

- Overall contract audit: **PASS**
- Report SHA-256: `68719221a26ad5bb6cfcdb02cb6aac5c36e30867a00fcd51dd81bf61cfa58e08`
- Benchmark SHA-256: `a6bf3900fe908e5d5cbf13056deef3b33aed1ac7accbfdc093671cadcb18ac16`
- Probe SHA-256: `471d81baaffd18f996774e55359c101e161b947845d208b16a1b2d247bbbabef`
- Baseline: **PASS**

## Baseline metrics

| Metric | Value |
|---|---:|
| Workloads | 4 |
| Rows | 8 |
| Raw samples | 24 |
| Witnesses | 8 |
| Witness fields checked | 52 |
| Maximum recompute relative error | 0.000e+00 |
| Sequential minimum work (s) | 0.481536 |

## Legacy and compatibility probes

- Legacy benchmark false passes: **16/16**
- Legacy expectation mismatches: **0**
- Older strict auditor baseline: **REJECTED**
- Older strict auditor error: `gemm[0].rows[0]: unexpected keys ['witness']`
- Legal serialization controls accepted: **6/6**

## Mutation results

| Mutation | Strict | Legacy |
|---|---|---|
| `gemm_witness_missing` | REJECTED | ACCEPTED |
| `gemm_witness_kind` | REJECTED | ACCEPTED |
| `gemm_witness_calls` | REJECTED | ACCEPTED |
| `gemm_witness_calls_bool` | REJECTED | ACCEPTED |
| `gemm_witness_input_type` | REJECTED | ACCEPTED |
| `gemm_witness_input_negative` | REJECTED | ACCEPTED |
| `gemm_witness_input_oob` | REJECTED | ACCEPTED |
| `gemm_witness_output_type` | REJECTED | ACCEPTED |
| `gemm_witness_output_negative` | REJECTED | ACCEPTED |
| `gemm_witness_output_oob` | REJECTED | ACCEPTED |
| `gemm_witness_row_mismatch` | REJECTED | ACCEPTED |
| `gemm_witness_rtol_loose` | REJECTED | ACCEPTED |
| `gemm_witness_atol_negative` | REJECTED | ACCEPTED |
| `step_witness_missing_separation` | REJECTED | ACCEPTED |
| `step_witness_separation_zero` | REJECTED | ACCEPTED |
| `step_witness_input_oob` | REJECTED | ACCEPTED |

## Interpretation limits

This audit establishes internal report and witness consistency only. It does not establish that a thread count is optimal on another runner, that a performance difference is statistically significant, or that any physical engineering target has been met.
