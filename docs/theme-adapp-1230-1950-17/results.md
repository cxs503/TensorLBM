# Cumulant SGS coefficients in the differentiable GEMM step

- Overall checks: 4/4
- Forward bitwise equivalence: 3/3
- Invalid inputs rejected: 16/16
- Maximum AD/FD relative error: 2.250e-07

| Closure | tau rel. err | coefficient rel. err | directional f rel. err |
|---|---:|---:|---:|
| C_s | 4.965e-08 | 2.250e-07 | 1.714e-09 |
| C_w | 1.756e-08 | 1.287e-08 | 1.096e-08 |
| C_v | 3.196e-08 | 3.932e-08 | 5.275e-10 |

Independent engineering review remains pending.
