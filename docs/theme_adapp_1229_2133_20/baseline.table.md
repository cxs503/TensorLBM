# tensorlbm.adapp.t13.ad_step_micro.v1

- duration_s: 0.738002
- duration_within_budget: True
- all_correctness_passed: True
- max_forward_relative_error: 4.872e-16
- max_directional_fd_relative_error: 1.496e-08
- min_negative_control_relative_difference: 8.327e-03
- peak_rss_mb: 1067.109375

| workload | forward ms | backward ms | total ms | total MLUPS | backward/forward | total latency vs eager |
|---|---:|---:|---:|---:|---:|---:|
| eager_periodic | 6.503 | 13.425 | 19.928 | 0.087 | 2.065 | 1.000 |
| eager_soft | 7.283 | 15.693 | 23.385 | 0.074 | 2.155 | 1.000 |
| gemm_split_periodic | 4.952 | 5.965 | 10.829 | 0.160 | 1.205 | 0.543 |
| gemm_split_soft | 6.635 | 8.375 | 14.829 | 0.117 | 1.262 | 0.634 |
| gemm_packed_periodic | 4.887 | 5.628 | 10.301 | 0.168 | 1.152 | 0.517 |
| gemm_packed_soft | 6.313 | 7.792 | 14.380 | 0.120 | 1.234 | 0.615 |
