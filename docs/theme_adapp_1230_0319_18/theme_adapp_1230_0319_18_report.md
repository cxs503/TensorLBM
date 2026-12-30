# HONEST-FAIL — SUBOFF epsilon saturation hypothesis falsified

## Contract

The probe runs the real two-step bare-hull drag chain. The predeclared matrix is `L={4,8} x {FP64,FP32} x {GEMM,eager} x epsilon={0.35,0.50,0.65}`. Primary central differences use `h=1e-3` in FP64 and `h=1e-2` in FP32. The acceptance thresholds are `1e-6` and `1e-3` relative error respectively.

## Primary results

| L | dtype | solver | epsilon | Cd | AD dCd/deps | FD dCd/deps | rel. error | pass |
|---:|---|---|---:|---:|---:|---:|---:|:---:|
| 4 | float64 | gemm | 0.35 | 51.8195719472 | 248.867572733 | 248.867517523 | 2.218e-07 | yes |
| 4 | float64 | gemm | 0.50 | 102.408582184 | 425.83843504 | 425.838406834 | 6.624e-08 | yes |
| 4 | float64 | gemm | 0.65 | 179.303110343 | 596.386301488 | 596.386061469 | 4.025e-07 | yes |
| 4 | float64 | eager | 0.35 | 51.8195719472 | 248.867572733 | 248.867517523 | 2.218e-07 | yes |
| 4 | float64 | eager | 0.50 | 102.408582184 | 425.83843504 | 425.838406834 | 6.624e-08 | yes |
| 4 | float64 | eager | 0.65 | 179.303110343 | 596.386301488 | 596.386061469 | 4.025e-07 | yes |
| 4 | float32 | gemm | 0.35 | 51.8195343018 | 248.867599487 | 248.870849609 | 1.306e-05 | yes |
| 4 | float32 | gemm | 0.50 | 102.408630371 | 425.838348389 | 425.828552246 | 2.300e-05 | yes |
| 4 | float32 | gemm | 0.65 | 179.302978516 | 596.386108398 | 596.368408203 | 2.968e-05 | yes |
| 4 | float32 | eager | 0.35 | 51.8195228577 | 248.867507935 | 248.870666504 | 1.269e-05 | yes |
| 4 | float32 | eager | 0.50 | 102.408638 | 425.838317871 | 425.827026367 | 2.652e-05 | yes |
| 4 | float32 | eager | 0.65 | 179.302978516 | 596.386047363 | 596.366882324 | 3.214e-05 | yes |
| 8 | float64 | gemm | 0.35 | 26.7991989015 | 107.477996052 | 107.478128529 | 1.233e-06 | no |
| 8 | float64 | gemm | 0.50 | 47.1645666723 | 165.952613383 | 165.952685926 | 4.371e-07 | yes |
| 8 | float64 | gemm | 0.65 | 77.0857367771 | 234.637091815 | 234.637164266 | 3.088e-07 | yes |
| 8 | float64 | eager | 0.35 | 26.7991989015 | 107.477996052 | 107.478128529 | 1.233e-06 | no |
| 8 | float64 | eager | 0.50 | 47.1645666723 | 165.952613383 | 165.952685926 | 4.371e-07 | yes |
| 8 | float64 | eager | 0.65 | 77.0857367771 | 234.637091815 | 234.637164266 | 3.088e-07 | yes |
| 8 | float32 | gemm | 0.35 | 26.7991008759 | 107.477966309 | 107.488540649 | 9.838e-05 | yes |
| 8 | float32 | gemm | 0.50 | 47.1644248962 | 165.952590942 | 165.957458496 | 2.933e-05 | yes |
| 8 | float32 | gemm | 0.65 | 77.0856552124 | 234.637084961 | 234.648132324 | 4.708e-05 | yes |
| 8 | float32 | eager | 0.35 | 26.7991008759 | 107.477958679 | 107.48815918 | 9.490e-05 | yes |
| 8 | float32 | eager | 0.50 | 47.1644363403 | 165.952636719 | 165.957260132 | 2.786e-05 | yes |
| 8 | float32 | eager | 0.65 | 77.0856399536 | 234.637023926 | 234.647750854 | 4.572e-05 | yes |

Primary matrix: **22/24** passed; FP64 **10/12**, max relative error **1.233e-06**; FP32 **12/12**, max relative error **9.838e-05**.

## Confirmatory finite-difference check

The two FP64 primary misses occur only at `L=8, epsilon=0.35`. A confirmatory central difference with `h=1e-4` keeps the `1e-6` threshold unchanged and checks whether the primary miss is truncation error.

Confirmatory FP64: **12/12** passed; max relative error **1.232e-08**.

## Predeclared saturation probe

The predeclared hypothesis was that `epsilon=0.05` at `L=4` would produce a fully saturated map and a finite zero gradient. It is falsified: transition cells remain and the full-chain gradient is nonzero.

| dtype | solver | saturated fraction | transition cells | min abs SDF | AD gradient | FD gradient | hypothesis |
|---|---|---:|---:|---:|---:|---:|:---:|
| float64 | gemm | 0.958984 | 63 | 0.00247845 | -16.332 | -16.3298 | falsified |
| float64 | eager | 0.958984 | 63 | 0.00247845 | -16.332 | -16.3298 | falsified |
| float32 | gemm | 0.958984 | 63 | 0.00247845 | -16.332 | -16.2752 | falsified |
| float32 | eager | 0.958984 | 63 | 0.00247845 | -16.332 | -16.2746 | falsified |

Saturation hypothesis: **0/4** supported; maximum absolute AD gradient **16.332**.

## Diagnostic fully saturated probe

After the predeclared hypothesis failed, `epsilon=2e-5` was probed as a diagnostic fully saturated case. This is not a replacement acceptance gate.

| dtype | solver | saturated fraction | transition cells | AD gradient | FD gradient | pass |
|---|---|---:|---:|---:|---:|:---:|
| float64 | gemm | 1.000000 | 0 | 0.000e+00 | 0.000e+00 | yes |
| float64 | eager | 1.000000 | 0 | 0.000e+00 | 0.000e+00 | yes |
| float32 | gemm | 1.000000 | 0 | 0.000e+00 | 0.000e+00 | yes |
| float32 | eager | 1.000000 | 0 | 0.000e+00 | 0.000e+00 | yes |

Diagnostic saturated probe: **4/4** passed; maximum absolute AD gradient **0.000e+00**.

## Diagnostic epsilon scan

This scan was added after the predeclared hypothesis failed. It is diagnostic, not a replacement acceptance gate.

| epsilon | saturated fraction | transition cells | min abs SDF |
|---:|---:|---:|---:|
| 0.05 | 0.958984 | 63 | 0.00247845 |
| 0.02 | 0.996745 | 5 | 0.00247845 |
| 0.005 | 0.998698 | 2 | 0.00247845 |
| 0.001 | 0.998698 | 2 | 0.00247845 |
| 0.0001 | 0.998698 | 2 | 0.00247845 |
| 2e-05 | 1.000000 | 0 | 0.00247845 |
| 1e-05 | 1.000000 | 0 | 0.00247845 |

## Interpretation and limits

- The tested non-saturated epsilon values have full-chain AD gradients consistent with central differences. The primary FP64 gate is 10/12 at the predeclared `h=1e-3`; the confirmatory `h=1e-4` run is 12/12 with the threshold unchanged.
- The predeclared `epsilon=0.05` map is not fully saturated: 63 transition cells remain and the full-chain gradient is nonzero. The diagnostic scan finds two near-zero-SDF cells (`min |SDF| = 0.00247845`) that stay in transition down to `epsilon=1e-4`; at `epsilon=2e-5` the map becomes fully saturated and the gradient is zero.
- These are two-step micro-rollouts for gradient qualification, not converged drag predictions. No experimental C_T error claim is made.
- Independent review is still required; this report does not grant engineering acceptance.
