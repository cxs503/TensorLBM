# Differentiable GEMM precision regression evidence

All values are injected from the JSON record.

## Invalid requests

| case | accepted | exception | collision calls | force calls | contract rejection |
|---|---:|---|---:|---:|---:|
| mrt-float32 | False | ValueError | 0 | 0 | True |
| mrt-bfloat16 | False | ValueError | 0 | 0 | True |
| mrt-magic | False | ValueError | 0 | 0 | True |
| cumulant-float32 | False | ValueError | 0 | 0 | True |
| cumulant-bfloat16 | False | ValueError | 0 | 0 | True |
| cumulant-magic | False | ValueError | 0 | 0 | True |
| bgk-magic | False | ValueError | 0 | 0 | True |
| bgk-none | False | ValueError | 0 | 0 | True |
| bgk-integer | False | ValueError | 0 | 0 | True |
| bgk-float32-on-fp32-state | False | ValueError | 0 | 0 | True |
| bgk-bfloat16-on-fp32-state | False | ValueError | 0 | 0 | True |
| mrt-float32-before-force | False | ValueError | 0 | 0 | True |
| cumulant-float32-before-force | False | ValueError | 0 | 0 | True |
| bgk-magic-before-force | False | ValueError | 0 | 0 | True |

## Legal paths

| case | AD | FD | relative error | pass |
|---|---:|---:|---:|---:|
| bgk-float64 | 5.154264070039e-06 | 5.154264032725e-06 | 7.240e-09 | True |
| bgk-float32 | 5.154261820076e-06 | 5.154264032725e-06 | 4.293e-07 | True |
| mrt-float64 | 5.340806220278e-06 | 5.340806227448e-06 | 1.342e-09 | True |
| cumulant-float64 | 5.489168619407e-06 | 5.489168588256e-06 | 5.675e-09 | True |

## Summary

- Invalid requests rejected before execution: 14/14
- Legal paths passed: 4/4
- Maximum AD/FD relative error: 4.293e-07
- Aggregate pass: True

The finite-difference reference is a directional derivative of the same discrete objective. It is not a continuum or experimental validation.
