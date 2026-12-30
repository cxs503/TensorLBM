# tensorlbm.adapp.t13.mrt_cumulant_micro.v1

- duration_s: 1.132053
- duration_within_budget: True
- all_correctness_passed: True
- max_forward_relative_error: 1.124e-16
- max_directional_fd_relative_error: 5.283e-08
- min_negative_control_relative_difference: 6.430e-04

| workload | forward ms | backward ms | total ms | total MLUPS | backward/forward | total latency vs eager |
|---|---:|---:|---:|---:|---:|---:|
| eager_mrt_periodic | 4.402 | 7.604 | 12.005 | 0.043 | 1.727 | 1.000 |
| eager_mrt_soft | 4.790 | 8.300 | 13.090 | 0.039 | 1.733 | 1.000 |
| eager_cumulant_periodic | 6.138 | 9.686 | 15.834 | 0.032 | 1.578 | 1.000 |
| eager_cumulant_soft | 6.682 | 10.450 | 17.119 | 0.030 | 1.564 | 1.000 |
| gemm_mrt_periodic | 5.397 | 5.252 | 10.640 | 0.048 | 0.973 | 0.886 |
| gemm_mrt_soft | 6.260 | 6.228 | 12.588 | 0.041 | 0.995 | 0.962 |
| gemm_cumulant_periodic | 7.118 | 7.313 | 14.431 | 0.035 | 1.027 | 0.911 |
| gemm_cumulant_soft | 7.965 | 8.312 | 16.276 | 0.031 | 1.044 | 0.951 |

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
