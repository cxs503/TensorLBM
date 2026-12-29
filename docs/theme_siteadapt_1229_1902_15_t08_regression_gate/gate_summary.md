# Cross-run throughput regression gate evidence

- thresholds: max_ratio=1.25, min_delta_ns=50000, require_disjoint=True
- reports: archive, run1, run2, run3, noise1, noise2, noise3, noise4, noise5, noise6, noise7, noise8, noise9, noise10, noise11, noise12

## Primary pairs

| pair | status | compared | regressed | max ratio | min ratio | median ratio |
|---|---|---:|---:|---:|---:|---:|
| archive_vs_run1 | PASS | 12 | 0 | 0.9974 | 0.8656 | 0.9901 |
| archive_vs_run2 | PASS | 12 | 0 | 1.2354 | 0.9397 | 1.0486 |
| archive_vs_run3 | PASS | 12 | 0 | 0.9944 | 0.8355 | 0.9873 |
| run1_vs_run2 | PASS | 12 | 0 | 1.2669 | 0.9956 | 1.0796 |
| run1_vs_run3 | PASS | 12 | 0 | 0.9988 | 0.9651 | 0.9956 |
| run2_vs_run3 | PASS | 12 | 0 | 1.0016 | 0.7832 | 0.9226 |
| run1_self | PASS | 12 | 0 | 1.0000 | 1.0000 | 1.0000 |

## Run-to-run noise matrix (fresh runs only, all ordered pairs)

- fresh runs: 15, ordered pairs: 210, status counts: {'PASS': 194, 'REGRESSION': 16}
- pairs flagged as REGRESSION: 16
- baselines whose regression is confirmed by a second candidate run: 4

| route | pairs | min ratio | median ratio | max ratio | regressed |
|---|---:|---:|---:|---:|---:|
| bf16_fp32_accum[19, 518, 257]/torch_bf16 | 210 | 0.7708 | 1.0000 | 1.2973 | 12 |
| bf16_fp32_accum[19, 518, 257]/torch_fp32_accum | 210 | 0.9438 | 1.0000 | 1.0596 | 0 |
| bf16_fp32_accum[27, 29, 257]/torch_bf16 | 210 | 0.7546 | 1.0000 | 1.3252 | 4 |
| bf16_fp32_accum[27, 29, 257]/torch_fp32_accum | 210 | 0.9219 | 1.0000 | 1.0847 | 0 |
| bf16_fp32_accum[64, 64, 64]/torch_bf16 | 210 | 0.7934 | 1.0000 | 1.2603 | 3 |
| bf16_fp32_accum[64, 64, 64]/torch_fp32_accum | 210 | 0.9713 | 1.0000 | 1.0295 | 0 |
| fp64[19, 19, 1024]/small_k | 210 | 0.7032 | 1.0000 | 1.4220 | 12 |
| fp64[19, 19, 1024]/torch_mm | 210 | 0.7813 | 1.0000 | 1.2799 | 0 |
| fp64[19, 19, 257]/small_k | 210 | 0.8761 | 1.0000 | 1.1414 | 0 |
| fp64[19, 19, 257]/torch_mm | 210 | 0.7521 | 1.0000 | 1.3296 | 0 |
| fp64[27, 19, 257]/small_k | 210 | 0.7759 | 1.0000 | 1.2888 | 0 |
| fp64[27, 19, 257]/torch_mm | 210 | 0.8093 | 1.0000 | 1.2356 | 0 |

## Post-hoc threshold sweep over the same fresh-run pairs

| max_ratio | ordered pairs | flagged |
|---:|---:|---:|
| 1.25 | 210 | 16 |
| 1.35 | 210 | 12 |
| 1.50 | 210 | 0 |
| 2.00 | 210 | 0 |

## Archived baseline versus fresh runs

| candidate | status | max ratio | regressed rows |
|---|---|---:|---|
| run1 | PASS | 0.9974 | - |
| run2 | PASS | 1.2354 | - |
| run3 | PASS | 0.9944 | - |
| noise1 | PASS | 0.9970 | - |
| noise2 | PASS | 1.0618 | - |
| noise3 | REGRESSION | 1.4056 | bf16_fp32_accum[19, 518, 257]/torch_bf16, fp64[19, 19, 1024]/small_k |
| noise4 | PASS | 1.0214 | - |
| noise5 | PASS | 0.9981 | - |
| noise6 | PASS | 0.9993 | - |
| noise7 | PASS | 1.0033 | - |
| noise8 | PASS | 1.0126 | - |
| noise9 | PASS | 1.0046 | - |
| noise10 | PASS | 1.3176 | - |
| noise11 | PASS | 1.0008 | - |
| noise12 | PASS | 1.0059 | - |

- mutation battery: 30/30 caught, uncaught=[], mismatch=[], crashes=[]

## Synthetic sensitivity sweep (gate characterisation only)

| factor | status | regressed | max ratio |
|---:|---|---:|---:|
| 1.05 | PASS | 0 | 1.0473 |
| 1.10 | PASS | 0 | 1.0971 |
| 1.20 | PASS | 0 | 1.1969 |
| 1.25 | PASS | 0 | 1.2468 |
| 1.30 | REGRESSION | 4 | 1.2966 |
| 1.50 | REGRESSION | 6 | 1.4961 |
| 2.00 | REGRESSION | 10 | 1.9948 |
| 3.00 | REGRESSION | 12 | 2.9922 |
