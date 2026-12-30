# tensorlbm.adapp.t13.mrt_cumulant_micro.v1

- duration_s: 1.116368
- duration_within_budget: True
- all_correctness_passed: True
- max_forward_relative_error: 1.124e-16
- max_directional_fd_relative_error: 5.283e-08
- min_negative_control_relative_difference: 6.430e-04

| workload | forward ms | backward ms | total ms | total MLUPS | backward/forward | total latency vs eager |
|---|---:|---:|---:|---:|---:|---:|
| eager_mrt_periodic | 4.394 | 7.593 | 12.006 | 0.043 | 1.728 | 1.000 |
| eager_mrt_soft | 4.773 | 8.297 | 13.110 | 0.039 | 1.738 | 1.000 |
| eager_cumulant_periodic | 6.085 | 9.630 | 15.722 | 0.033 | 1.582 | 1.000 |
| eager_cumulant_soft | 6.522 | 10.399 | 16.942 | 0.030 | 1.594 | 1.000 |
| gemm_mrt_periodic | 5.343 | 5.251 | 10.592 | 0.048 | 0.983 | 0.882 |
| gemm_mrt_soft | 6.208 | 6.225 | 12.462 | 0.041 | 1.003 | 0.951 |
| gemm_cumulant_periodic | 7.066 | 7.316 | 14.382 | 0.036 | 1.035 | 0.915 |
| gemm_cumulant_soft | 7.934 | 8.314 | 16.243 | 0.032 | 1.048 | 0.959 |

## Directional derivative gates

| workload | direction | AD | FD | relative error | pass |
|---|---|---:|---:|---:|---|
| eager_mrt_periodic | tau | -5.245975304e-02 | -5.245975032e-02 | 5.179e-08 | True |
| eager_mrt_periodic | rate | 1.214245396e+01 | 1.214245396e+01 | 6.541e-11 | True |
| eager_mrt_soft | tau | -1.917570392e-01 | -1.917570396e-01 | 1.999e-09 | True |
| eager_mrt_soft | rate | 5.838749764e+00 | 5.838749763e+00 | 2.886e-10 | True |
| eager_mrt_soft | weight | -8.793627624e-02 | -8.793627249e-02 | 4.273e-08 | True |
| eager_cumulant_periodic | tau | -4.923594997e-02 | -4.923595220e-02 | 4.539e-08 | True |
| eager_cumulant_periodic | rate | 3.380195793e-01 | 3.380195821e-01 | 8.400e-09 | True |
| eager_cumulant_soft | tau | -1.609947130e-01 | -1.609947158e-01 | 1.704e-08 | True |
| eager_cumulant_soft | rate | 6.415065719e-02 | 6.415065679e-02 | 6.225e-09 | True |
| eager_cumulant_soft | weight | -6.246878246e-02 | -6.246878437e-02 | 3.061e-08 | True |
| gemm_mrt_periodic | tau | -5.245975304e-02 | -5.245975032e-02 | 5.179e-08 | True |
| gemm_mrt_periodic | rate | 1.214245396e+01 | 1.214245396e+01 | 6.541e-11 | True |
| gemm_mrt_soft | tau | -1.917570392e-01 | -1.917570391e-01 | 3.170e-10 | True |
| gemm_mrt_soft | rate | 5.838749764e+00 | 5.838749763e+00 | 2.886e-10 | True |
| gemm_mrt_soft | weight | -8.793627624e-02 | -8.793627160e-02 | 5.283e-08 | True |
| gemm_cumulant_periodic | tau | -4.923594997e-02 | -4.923595220e-02 | 4.539e-08 | True |
| gemm_cumulant_periodic | rate | 3.380195793e-01 | 3.380195821e-01 | 8.400e-09 | True |
| gemm_cumulant_soft | tau | -1.609947130e-01 | -1.609947144e-01 | 8.769e-09 | True |
| gemm_cumulant_soft | rate | 6.415065719e-02 | 6.415065901e-02 | 2.839e-08 | True |
| gemm_cumulant_soft | weight | -6.246878246e-02 | -6.246878081e-02 | 2.626e-08 | True |

## Baseline regression

- compatible: True
- max_allowed_ratio: 1.35
- passed: True
- worst row: eager_mrt_soft/total = 1.001600
