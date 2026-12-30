# SUBOFF softness-epsilon full-chain Hessian probe

## Scope and method

The real two-step bare-hull drag objective is evaluated in float64 for `L={4,8}`, `solver={gemm,eager}` and `epsilon={0.35,0.50,0.65}`. The scalar HVP is computed by reverse-mode AD. Its reference is the central difference of the first-order AD gradient with `h=0.0001`; the predeclared relative tolerance is `1e-06`.

## Numerical results

| L | solver | epsilon | loss | dLoss/depsilon | HVP | FD HVP | relative error | nonzero | gate |
|---:|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 4 | gemm | 0.35 | 51.8195719472 | 248.867572733 | 1181.54421081 | 1181.54422938 | 1.572e-08 | yes | met |
| 4 | gemm | 0.50 | 102.408582184 | 425.83843504 | 1181.30342928 | 1181.30341708 | 1.033e-08 | yes | met |
| 4 | gemm | 0.65 | 179.303110343 | 596.386301488 | 1060.04884018 | 1060.04882792 | 1.156e-08 | yes | met |
| 4 | eager | 0.35 | 51.8195719472 | 248.867572733 | 1181.54421081 | 1181.54422938 | 1.572e-08 | yes | met |
| 4 | eager | 0.50 | 102.408582184 | 425.83843504 | 1181.30342928 | 1181.30341708 | 1.033e-08 | yes | met |
| 4 | eager | 0.65 | 179.303110343 | 596.386301488 | 1060.04884018 | 1060.04882792 | 1.156e-08 | yes | met |
| 8 | gemm | 0.35 | 26.7991989015 | 107.477996052 | 346.818694873 | 346.818680863 | 4.040e-08 | yes | met |
| 8 | gemm | 0.50 | 47.1645666723 | 165.952613383 | 425.154506774 | 425.154529522 | 5.351e-08 | yes | met |
| 8 | gemm | 0.65 | 77.0857367771 | 234.637091815 | 490.7106863 | 490.710686119 | 3.672e-10 | yes | met |
| 8 | eager | 0.35 | 26.7991989015 | 107.477996052 | 346.818694873 | 346.818680863 | 4.040e-08 | yes | met |
| 8 | eager | 0.50 | 47.1645666723 | 165.952613383 | 425.154506774 | 425.154529523 | 5.351e-08 | yes | met |
| 8 | eager | 0.65 | 77.0857367771 | 234.637091815 | 490.7106863 | 490.71068612 | 3.669e-10 | yes | met |

Matrix: **12/12** numerical gates met; maximum relative error **5.351e-08**. Absolute HVP range **346.819** to **1181.54**; positive/negative/zero counts **12/0/0**.

## GEMM/eager parity

| L | epsilon | loss rel. diff | gradient rel. diff | HVP rel. diff | gate |
|---:|---:|---:|---:|---:|:---:|
| 4 | 0.35 | 5.485e-16 | 4.568e-16 | 7.698e-16 | met |
| 4 | 0.50 | 5.551e-16 | 5.339e-16 | 0.000e+00 | met |
| 4 | 0.65 | 7.926e-16 | 3.813e-16 | 1.072e-15 | met |
| 8 | 0.35 | 0.000e+00 | 0.000e+00 | 9.834e-16 | met |
| 8 | 0.50 | 1.507e-16 | 3.425e-16 | 5.348e-16 | met |
| 8 | 0.65 | 1.844e-16 | 7.268e-16 | 0.000e+00 | met |

Solver parity: **6/6** gates met; maximum relative difference **1.072e-15**.

## Interpretation and limits

- The reference is a finite difference of the discrete first-order AD gradient, so the check isolates second-order reverse-mode correctness rather than comparing against a continuous-physics curvature.
- The nonzero-HVP gate prevents a vacuous pass in a saturated or disconnected map.
- These two-step micro-rollouts qualify derivatives only. They are not converged drag predictions, make no experimental C_T error claim, and do not grant engineering acceptance.
- Independent review is pending; the predeclared tolerance was not relaxed.
