# X82 - uncertainty-aware SUBOFF drag-sensitivity audit

## Scope and method

- Replayed **100** archived X56 runs; **100** are non-stationary.
- Recomputed all point elasticities from archived C_T window means and independently validated every window against dense force histories.
- Applied 2000 paired circular moving-block replicates per group at block lengths [3, 5, 10].
- The same resampled indices were used for base/plus/minus histories and for all seven parameters within a group.
- No solver step or remote job was run. Every elasticity is diagnostic; no valid C_T or experimental-error claim is made.

## Point-estimate reproduction

- Rows reproduced: **126/126**.
- Maximum elasticity relative difference: **0.000e+00** (gate <= 1e-12).
- Maximum raw-force-to-window relative difference: **4.621e-16** (gate <= 1e-12).

## Predeclared hypothesis checks

| Check | Result | Key number |
|---|---|---:|
| H1 exact reproduction | yes | 0.000e+00 |
| H2 eps rank 1 in all primary groups | yes | min top-1 probability 1.000000 |
| H3 u_in rank 2 and negative in all primary groups | yes | min rank-2 probability 1.000000; min sign stability 1.000000 |
| H4 a parameter CI95 crosses zero in >=6 groups | no | max 0/12 |
| H5 eps rank 1 across block lengths | yes | min top-1 probability 1.000000 over 36 groups |

## Decision table

| Parameter | Median abs. point elasticity | Median CI95 half-width | Min sign stability | Mean top-1 probability | Mean rank | Zero-crossing groups |
|---|---:|---:|---:|---:|---:|---:|
| eps | 2.16107 | 0.0196737 | 1 | 1 | 1 | 0/12 |
| u_in | 0.934001 | 0.00693745 | 1 | 0 | 2 | 0/12 |
| r_over_l | 0.786605 | 0.00776613 | 1 | 0 | 3 | 0/12 |
| l_over_d_mult | 0.431519 | 0.00365696 | 1 | 0 | 4 | 0/12 |
| stern_len_mult | 0.104423 | 0.00189098 | 1 | 0 | 5 | 0/12 |
| nose_len_mult | 0.0396281 | 0.000730484 | 1 | 0 | 6.10963 | 0/12 |
| re | 0.0256194 | 0.00163192 | 1 | 0 | 6.89037 | 0/12 |

## Interpretation limits

- The bootstrap quantifies temporal variability inside each archived 60-step transient; it does not measure physical, geometric, or model-form uncertainty.
- Tail20 contains only 12 samples. Block-length checks 3/5/10 are reported, but none turns the source runs into stationary solutions.
- A high rank probability means the diagnostic ordering is stable under the declared resampling, not that the parameter is causally safest to optimize in a validated SUBOFF calculation.

Status: pending independent review.
