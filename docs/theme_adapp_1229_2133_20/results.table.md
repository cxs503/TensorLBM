# tensorlbm.adapp.t13.ad_step_micro.v1

- duration_s: 0.744124
- duration_within_budget: True
- all_correctness_passed: True
- max_forward_relative_error: 4.872e-16
- max_directional_fd_relative_error: 1.496e-08
- min_negative_control_relative_difference: 8.327e-03
- peak_rss_mb: 1072.078125

| workload | forward ms | backward ms | total ms | total MLUPS | backward/forward | total latency vs eager |
|---|---:|---:|---:|---:|---:|---:|
| eager_periodic | 6.266 | 13.174 | 19.358 | 0.089 | 2.102 | 1.000 |
| eager_soft | 7.561 | 15.492 | 23.320 | 0.074 | 2.049 | 1.000 |
| gemm_split_periodic | 5.084 | 5.693 | 10.681 | 0.162 | 1.120 | 0.552 |
| gemm_split_soft | 6.801 | 8.083 | 14.747 | 0.117 | 1.188 | 0.632 |
| gemm_packed_periodic | 4.759 | 5.573 | 10.253 | 0.169 | 1.171 | 0.530 |
| gemm_packed_soft | 6.353 | 7.829 | 14.092 | 0.123 | 1.232 | 0.604 |

## Baseline regression

- compatible: True
- max_allowed_ratio: 1.35
- passed: True
- worst row: eager_soft/forward = 1.038117
