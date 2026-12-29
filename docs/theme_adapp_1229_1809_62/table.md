# Audit tables — WMLES implicit friction-velocity change

## 1. Published claim reconciliation

| block | rows | stored | recomputed | largest deviation |
|---|---|---|---|---|
| forward bitwise parity | 12 | 12 | 12 | max residual fp64 2.776e-17, fp32 6.227e-09 |
| gradient rows | 48 | 48 | 48 | ad 0.000e+00, fd 0.000e+00 |

Stored forward values reproduced exactly: 12/12 actual, 12/12 expected.

Zero-mask rows: 16; derivative-accuracy rows: 32; recomputed max relative error fp64 6.647e-11, fp32 1.339e-07.

## 2. Pre-change versus post-change production solver

| law | points | bitwise differs | material changes | non-zero-u material | endpoint collapses | other | max rel diff | y+ range of material changes |
|---|---|---|---|---|---|---|---|---|
| log | 72 | 41 | 41 | 35 | 35 | 0 | 1.000e+00 | 0 – 10.89 |
| spalding | 72 | 6 | 6 | 0 | 0 | 0 | 1.000e+00 | 0 – 0 |
| reichardt | 72 | 6 | 6 | 0 | 0 | 0 | 1.000e+00 | 0 – 0 |

## 3. Zero and near-zero tangential velocity

| law | u_tau(0) | u_tau(1e-300) | jump | du_tau/du at 0 | du_tau/du at 1e-12 | du_tau/dnu at 1e-12 | viscous reference du_tau/dnu |
|---|---|---|---|---|---|---|---|
| log | 0.000000e+00 | 7.906657e-05 | 7.906657e-05 | 0.000000e+00 | 4.100000e-01 | 7.906657e-02 | 1.290994e-05 |
| spalding | 0.000000e+00 | 1.000000e-12 | 1.000000e-12 | 0.000000e+00 | 1.290994e+04 | 1.290994e-05 | 1.290994e-05 |
| reichardt | 0.000000e+00 | 1.000000e-12 | 1.000000e-12 | 0.000000e+00 | 1.290994e+04 | 1.290994e-05 | 1.290994e-05 |

## 4. Directions the published table never exercised

| dtype | rows (same point) | pass | max rel err u | max rel err y | tolerance |
|---|---|---|---|---|---|
| fp64 | 6 | 6 | 4.506e-11 | 1.020e-10 | 1e-06 |
| fp32 | 6 | 6 | 5.518e-08 | 5.623e-08 | 1e-03 |

## 5. Central-difference step scan (fp64, non-zero rows)

| step scale | max relative deviation from AD |
|---|---|
| 0.01 | 2.525e-05 |
| 0.0001 | 2.523e-09 |
| 1e-05 | 2.831e-11 |
| 1e-06 | 3.962e-10 |
| 1e-08 | 2.080e-08 |

Reviewed step scale 1e-05: max relative deviation 2.831e-11; rows within a factor of ten of their best scale: 6/6.

## 6. FP32 parameter-location shift of the reference

Rows: 12 (non-zero: 9); max relative shift 5.356e-08; max absolute shift 1.630e-09.

## 7. Input probes

| id | target | input | outcome | value |
|---|---|---|---|---|
| P01 | production | u = 0, log | value | 0 |
| P02 | production | u = 0, spalding | value | 0 |
| P03 | production | u = 0, reichardt | value | 0 |
| P04 | production | u = 1e-300, log | value | 7.90666e-05 |
| P05 | production | u = 1e-12, log | value | 7.90666e-05 |
| P06 | production | u = -0.03, spalding | value | 0.00463043 |
| P07 | production | u = +0.03, spalding | value | 0.00463043 |
| P08 | probe | u = -0.03, spalding | raises ValueError | — |
| P09 | production | u = nan, spalding | nan | — |
| P10 | probe | u = nan, spalding | raises ValueError | — |
| P11 | production | u = inf, spalding | inf | — |
| P12 | probe | u = inf, spalding | raises ValueError | — |
| P13 | production | y = 0 | raises ValueError | — |
| P14 | production | nu = 0 | raises ValueError | — |
| P15 | production | kappa = 0, log | value | 0.000666667 |
| P16 | probe | kappa = 0, log | raises ValueError | — |
| P17 | production | kappa = -0.41, log | value | 4.32518e+22 |
| P18 | production | b = nan, log | value | 1.47971e-26 |
| P19 | probe | b = nan, log | raises ValueError | — |
| P20 | probe | nu_floor == nu | raises ValueError | — |
| P21 | probe | nu_floor = -1 | raises ValueError | — |
| P22 | probe | iterations = 1, log | value | 0.00894427 |
| P23 | probe | iterations = 0, log | raises ValueError | — |
| P24 | probe | unknown law | raises ValueError | — |
| P25 | probe | u as python list | value | 0.00463043, 0.00843187 |
| P26 | probe | u float16 | raises TypeError | — |
| P27 | probe | y as fp32 tensor, u fp64 | value | 0.00463043 |
| P28 | probe | non-contiguous u | value | 0.00463043, 0.0132203 |
| P29 | probe | mixed zero/positive u (forward, gradient) | value | 0, 0.00329713, 0, 0.0866713 |
| P30 | production | u = 0.03 log, kappa = 0.41 (reference) | value | 0.00329713 |

## 8. Iteration knob

| law | iterations | max rel err vs 80 | max residual |
|---|---|---|---|
| log | 1 | 1.713e+00 | 1.199e-01 |
| log | 5 | 1.523e-01 | 1.396e-02 |
| log | 10 | 2.341e-03 | 3.293e-04 |
| log | 20 | 3.329e-06 | 5.433e-07 |
| log | 80 | 0.000e+00 | 1.388e-17 |
| spalding | 1 | 1.656e+00 | 2.290e-01 |
| spalding | 5 | 7.145e-02 | 4.622e-03 |
| spalding | 10 | 2.126e-03 | 4.040e-04 |
| spalding | 20 | 2.145e-06 | 4.281e-07 |
| spalding | 80 | 0.000e+00 | 6.939e-18 |
| reichardt | 1 | 1.650e+00 | 2.530e-01 |
| reichardt | 5 | 6.895e-02 | 8.188e-03 |
| reichardt | 10 | 2.217e-03 | 2.757e-04 |
| reichardt | 20 | 1.097e-06 | 1.338e-07 |
| reichardt | 80 | 0.000e+00 | 2.776e-17 |

Gradient at one iteration: 4.257411e-03 versus reference 1.289459e-03 (relative error 2.302e+00).

## 9. Spalding inverse saturation (pre-existing)

| target y+ | u+ returned | y+ recovered | ratio |
|---|---|---|---|
| 1e+05 | 33.281 | 100000 | 1 |
| 1e+06 | 38.8965 | 1e+06 | 1 |
| 1.5e+06 | 39.8854 | 1.5e+06 | 1 |
| 1.56e+06 | 39.9811 | 1.56e+06 | 1 |
| 1.6e+06 | 60 | 1.57216e+06 | 0.982598 |
| 2e+06 | 60 | 1.57216e+06 | 0.786078 |
| 1e+07 | 60 | 1.57216e+06 | 0.157216 |

## 10. Naive autograd through the production bisection

| law | max relative error vs central difference |
|---|---|
| log | 4.008e-01 |
| spalding | 3.349e-01 |
| reichardt | 3.012e-01 |

## 11. Validity range of the published states

| baseline | law | y+ at the three roots |
|---|---|---|
| active_floor | log | 18.31, 41.92, 71.98 |
| active_floor | spalding | 19.83, 43.12, 73 |
| active_floor | reichardt | 19.18, 41, 70.05 |
| inactive_floor | log | 4.946, 10.89, 18.31 |
| inactive_floor | spalding | 6.946, 12.65, 19.83 |
| inactive_floor | reichardt | 6.962, 12.52, 19.18 |

Largest log-versus-Spalding root difference at the published states: 2.879e-01.

## 12. Production roots against an independent wide-bracket reference

| law | points | material error points | collapsed on viscous estimate | max rel err | max abs residual | affected y+ range |
|---|---|---|---|---|---|---|
| log | 66 | 0 | 0 | 0.000e+00 | 4.441e-16 | n/a |
| spalding | 66 | 0 | 0 | 1.790e-12 | 2.220e-16 | n/a |
| reichardt | 66 | 28 | 28 | 7.403e-03 | 2.026e-03 | 0.07071 – 3.87 |
