# H2 preregistration — wall treatment and viscosity-floor sensitivity

Created: 2026-12-29T15:09:23Z

## Decision and alternatives

Decide whether the archived 19x C_T swing at Re=1.2e7 is caused by (a) an under-resolved boundary layer/grid viscosity floor, (b) statistical non-stationarity, or (c) a wall-model/force-closure coupling defect.

## Blind prediction

**Primary bet: (c).** Lowering `nu_floor` in the wall-model arm will increase C_T by about 19x between 1e-3 and 5e-4, while pure bounce-back will not show a comparable swing. The wall-model y+ distribution and Reichardt wall-law friction will remain nearly invariant; the momentum-exchange tangential wall force will carry the change.

## Frozen distinguishing rules

- **(a)** If doubling L from 60 to 120 removes or shifts the largest swing, the under-resolution/grid-viscosity explanation is supported.
- **(b)** If a 3x longer window converges to the same C_T and passes the frozen stationarity test, statistical non-stationarity is rejected. If the value moves materially or remains non-stationary, (b) is supported.
- **(c)** If pure bounce-back does not swing while the wall-model arm swings, with invariant y+/wall-law friction but a large momentum-exchange force change, the coupling-defect explanation is supported.

Mixed outcomes remain mixed. No parameter or threshold will be changed after seeing results.

## Metrics and stationarity

Only total-force C_T is gated. Every value carries warmup flow-throughs, split-half difference, trend, block count, and Student-t 95% CI. A point is stationary only when warmup is at least 2 flow-throughs, the sample window is at least 20% of total steps, split-half difference is at most 2%, trend is at most 1%, CI95 is at most 1%, and at least 8 one-flow-through blocks are available.

## Planned runs

| Run | L | P | nu_floor | Wall treatment | Warm steps | Sample steps | Purpose |
|---|---:|---:|---:|---|---:|---:|---|
| sah2_wm_nf2_L60 | 60 | 16 | 2e-03 | wall_model | 20000 | 40000 | ladder high endpoint; first reproduction |
| sah2_wm_nf05_L60 | 60 | 16 | 5e-04 | wall_model | 20000 | 40000 | ladder low endpoint; first reproduction |
| sah2_wm_nf1_L60 | 60 | 16 | 1e-03 | wall_model | 20000 | 40000 | ladder intermediate |
| sah2_wm_nf07_L60 | 60 | 16 | 7e-04 | wall_model | 20000 | 40000 | ladder intermediate |
| sah2_bb_nf1_L60 | 60 | 16 | 1e-03 | pure_bounceback | 20000 | 40000 | mechanism (c) control |
| sah2_bb_nf05_L60 | 60 | 16 | 5e-04 | pure_bounceback | 20000 | 40000 | mechanism (c) control |
| sah2_wm_nf05_L120 | 120 | 16 | 5e-04 | wall_model | 10000 | 30000 | mechanism (a): double L |
| sah2_wm_nf05_L60_long | 60 | 16 | 5e-04 | wall_model | 20000 | 120000 | mechanism (b): 3x sampling window |

## Interpretation limits

The voxel staircase geometry is not changed in this lane. Pressure/friction decomposition is diagnostic only and is not used for acceptance. Final-field profiles are snapshot diagnostics, not substitutes for time-averaged stationarity evidence. Independent review is still required.
