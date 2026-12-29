# Unified AD/FD cross-validation

Six real objectives; four methods; fixed central-difference steps; FP32 roundoff-aware gates.

| case | param | AD64 | FD64 | rel64 | AD32 | FD32 | AD32/AD64 | FD32/AD64 | AD32/FD32 | FP32 FD tol | naive 1e-6 | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| gemm_bgk_tau | tau | 8.806386316e-02 | 8.806386307e-02 | 9.894e-10 | 3.390431404e-03 | 3.486871487e-03 | 9.615e-01 | 9.604e-01 | 2.766e-02 | 1.813e-01 | FAIL | naive_fail_roundoff_expected |
| gemm_mrt_s_e | s_e | 6.960590236e-04 | 6.960590326e-04 | 1.299e-08 | -3.259710502e-03 | -3.203749424e-03 | 5.683e+00 | 5.603e+00 | 1.747e-02 | 1.934e-01 | FAIL | naive_fail_roundoff_expected |
| gemm_cumulant_omega_even | omega_even | -5.862458592e-02 | -5.862458590e-02 | 3.928e-10 | 5.387377925e-03 | 5.364417564e-03 | 1.092e+00 | 1.092e+00 | 4.280e-03 | 1.167e-01 | FAIL | naive_fail_roundoff_expected |
| eager_bgk_tau | tau | 8.806386316e-02 | 8.806386327e-02 | 1.280e-09 | 3.391166218e-03 | 3.382563358e-03 | 9.615e-01 | 9.616e-01 | 2.543e-03 | 1.864e-01 | FAIL | naive_fail_roundoff_expected |
| eager_zouhe_inlet_ux | ux | 3.425998719e+00 | 3.425998719e+00 | 5.785e-11 | -4.892791510e-01 | -4.892944992e-01 | 1.143e+00 | 1.143e+00 | 3.137e-05 | 1.187e-03 | FAIL | naive_fail_roundoff_expected |
| wall_field_log_kappa | kappa | 1.368756618e-03 | 1.368756618e-03 | 4.969e-12 | 1.368756639e-03 | 1.368753030e-03 | 1.490e-08 | 2.622e-06 | 2.637e-06 | 1.000e-03 | FAIL | naive_fail_roundoff_expected |

- FP64 gate: 6/6
- Predeclared AD32/AD64 1e-3 gate (diagnostic): 1/6
- FP32 FD envelope: 6/6
- FP32 AD/FD pair envelope: 6/6
- Naive FP32 1e-6 failures: 6/6
- Naive failures explained by the roundoff envelope: 6/6
- Maximum FP64 AD/FD relative error: 1.299e-08
- Maximum FP32 AD/AD64 relative error: 5.683e+00
- Maximum FP32 FD/AD64 relative error: 5.603e+00
- Maximum FP32 AD/FD relative error: 2.766e-02
- Correctness gates: PASS
- Predeclared acceptance (includes AD32/AD64 hypothesis): FALSIFIED
