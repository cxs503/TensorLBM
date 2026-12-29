# BF16 backward bounds for MRT/cumulant and boundary closures

## Scope

The forward chain is exact FP64. Matrix-product VJPs use one or two BF16
operand terms with FP64/FP32 accumulation. Non-matrix operators quantize
intermediate gradient tensors; this is required for the elementwise D3Q19
cumulant chain. All cases use deterministic synthetic solver-local states.

## Predeclared gates

- split-BF16 rollout gradient relative L2: `<= 0.005`;
- FP32/FP64 accumulation relative L2: `<= 1e-05`;
- single-BF16 matrix normalized bound: `0.00782775878906`;
- split-BF16 matrix normalized bound: `3.05178109556e-05`;
- triple-BF16 matrix normalized bound: `1.19209293103e-07`.

## Matrix and operator bounds

| case | single max normalized | split max normalized | accumulation upper | pass |
|---|---:|---:|---:|:---:|
| bgk_moment_P | 1.180295e-03 | 1.689694e-06 | 2.020402e-08 | True |
| bgk_packed_M | 5.311822e-04 | 8.173800e-07 | 1.861466e-08 | True |
| mrt_relaxation | 5.310961e-04 | 7.859341e-07 | 1.805878e-08 | True |

The cumulant operator probe checks the per-tensor BF16 quantization bound
and the FP32 round-trip error of one/two BF16 terms.

## Rollout results

Scenarios: 9; passed: 0; failed: 9. Directions: 36; passed: 20; failed: 16. Triple-BF16 directions within limit: 29/36. GEMM-only split within limit: 32/36; triple: 36/36.

| scenario | direction | split all-op | triple all-op | split GEMM-only | triple GEMM-only | pass |
|---|---|---:|---:|---:|---:|:---:|
| bgk_periodic | state | 1.553069e-04 | 2.980169e-07 | 1.553015e-04 | 2.961791e-07 | True |
| bgk_periodic | tau | 1.957223e-01 | 1.035211e-04 | 5.208365e-02 | 3.239028e-04 | False |
| bgk_soft_weight | state | 7.087791e-05 | 1.366609e-07 | 6.931430e-05 | 1.338577e-07 | True |
| bgk_soft_weight | tau | 3.360897e-02 | 6.806488e-05 | 2.736340e-02 | 7.484625e-06 | False |
| bgk_soft_weight | weight | 6.501391e-02 | 1.161062e-04 | 5.785516e-05 | 1.172707e-07 | False |
| bgk_closures | inlet | 2.728287e-05 | 5.566534e-08 | 2.541003e-05 | 5.762651e-08 | True |
| bgk_closures | state | 2.720874e-05 | 4.770352e-08 | 2.169826e-05 | 4.068835e-08 | True |
| bgk_closures | tau | 5.134521e+00 | 8.487121e-03 | 1.629998e+00 | 3.266289e-03 | False |
| mrt_periodic | rate1 | 7.430383e-05 | 2.848871e-07 | 8.781027e-05 | 8.310514e-08 | False |
| mrt_periodic | rate2 | 2.331646e-03 | 3.586169e-07 | 5.395070e-03 | 1.932514e-07 | False |
| mrt_periodic | state | 5.822236e-06 | 1.071318e-08 | 3.370586e-06 | 4.717824e-09 | True |
| mrt_periodic | tau | 3.441367e-05 | 1.574976e-08 | 1.122712e-05 | 1.071908e-08 | False |
| mrt_soft_weight | rate1 | 4.482517e-05 | 2.672582e-08 | 4.215787e-05 | 2.910419e-08 | True |
| mrt_soft_weight | rate2 | 3.288233e-05 | 5.334738e-09 | 4.109948e-05 | 2.761919e-08 | True |
| mrt_soft_weight | state | 3.037978e-06 | 4.195653e-09 | 2.538407e-06 | 2.357749e-09 | True |
| mrt_soft_weight | tau | 2.321856e-05 | 1.241113e-08 | 1.481688e-05 | 5.451148e-09 | True |
| mrt_soft_weight | weight | 6.855014e-02 | 1.189695e-04 | 9.858563e-06 | 9.287778e-09 | False |
| mrt_closures | inlet | 7.853896e-06 | 1.740932e-09 | 7.529886e-08 | 1.920394e-11 | True |
| mrt_closures | rate1 | 1.406422e-04 | 3.521930e-07 | 2.386726e-04 | 3.231644e-07 | False |
| mrt_closures | rate2 | 5.927388e-05 | 7.880585e-08 | 1.506665e-04 | 3.782774e-08 | False |
| mrt_closures | state | 1.810317e-05 | 3.041783e-08 | 2.837581e-06 | 3.216916e-09 | True |
| mrt_closures | tau | 4.098255e-06 | 1.928745e-07 | 5.853726e-06 | 4.296102e-08 | False |
| cumulant_periodic | rate1 | 8.587221e-05 | 1.347956e-07 | 0.000000e+00 | 0.000000e+00 | False |
| cumulant_periodic | rate2 | 5.331683e-04 | 6.285201e-07 | 0.000000e+00 | 0.000000e+00 | False |
| cumulant_periodic | state | 1.016635e-05 | 2.078788e-08 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_periodic | tau | 5.335178e-05 | 6.038558e-08 | 0.000000e+00 | 0.000000e+00 | False |
| cumulant_soft_weight | rate1 | 2.971075e-06 | 6.529578e-10 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_soft_weight | rate2 | 6.275194e-07 | 2.691134e-08 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_soft_weight | state | 2.074805e-05 | 9.121699e-09 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_soft_weight | tau | 3.482509e-06 | 6.639200e-09 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_soft_weight | weight | 6.854585e-02 | 9.645694e-05 | 0.000000e+00 | 0.000000e+00 | False |
| cumulant_closures | inlet | 1.154541e-06 | 4.728677e-09 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_closures | rate1 | 1.799132e-05 | 5.433861e-08 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_closures | rate2 | 3.719811e-05 | 2.978966e-08 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_closures | state | 1.791227e-05 | 2.697487e-08 | 0.000000e+00 | 0.000000e+00 | True |
| cumulant_closures | tau | 8.538351e-05 | 6.674287e-08 | 0.000000e+00 | 0.000000e+00 | False |

## Interpretation and limits

A pass establishes numerical consistency for the declared small cases only.
It does not validate a physical flow, grid convergence, or production-scale
stability. The BF16 operations are emulated references, not hardware kernels.
The cumulant chain has no matrix-product accumulation; its FP32/FP64 control
therefore measures gradient-tensor storage, not dot-product accumulation.

Review status: pending independent review.
