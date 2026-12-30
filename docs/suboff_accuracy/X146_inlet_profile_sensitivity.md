# X146 — SUBOFF inlet-profile shape sensitivity

**Adjudication: SUPPORTED_MICRO.** Inlet-profile shape is not negligible at the micro scale under the predeclared rule.

## Scope and method

The unmodified production bare-hull runner is executed at L=20 and L=30 for 80 steps with Re=1000, u_in=0.06, D3Q19 BGK-Smagorinsky, and the production wall-model path. Four inlet treatments are compared: production far field, uniform equilibrium inlet, bulk-matched parabolic inlet, and bulk-matched 1/7-power-law inlet. The three equilibrium arms replace only incoming x- populations in the inlet operation; x-outgoing populations are not overwritten by that operation, although edge populations may still be updated by the lateral far-field operator. A production baseline repeat tests determinism.

Profiles are cell-centred and separable in y/z. The parabolic raw profile is `(1-eta_z^2)(1-eta_y^2)`; the power-law raw profile is `(1-|eta_z|)^(1/7)(1-|eta_y|)^(1/7)`. Each is scaled so its discrete cross-sectional mean equals u_in. This isolates profile shape at fixed bulk speed.

C_T normalization: `C_T = F_x / (0.5 * rho * u_in^2 * S_analytic), rho=1; S_analytic is the production analytic bare-hull wetted area`. Every C_T is diagnostic and explicitly not stationary. The main-anchor experimental reference is not applicable at Re=1000.

## Geometry and flow-through gates

| L | Cb | Cb error % | L/D | L/D error % | D/L | D/L error % | domain FTT steps | pass |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 20 | 0.7919 | 1.0125 | 8.57 | 0 | 0.11668 | 0.05080315 | 666.66667 | True |
| 30 | 0.7919 | 1.0125 | 8.57 | 0 | 0.11668 | 0.05080315 | 1000 | True |

## Production force histories

| L | arm | C_T mean | F_x mean | warmup FTT | half diff % | trend % | CI95 % | status | wall s |
|---:|:---|---:|---:|---:|---:|---:|---:|:---:|---:|
| 20 | x146_L20_production | 0.2707864514 | 0.06156348729 | 0.03 | 9.7163828 | 7.8043294 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 12.8477 |
| 20 | x146_L20_uniform | 0.2789867062 | 0.06342782089 | 0.03 | 7.4443682 | 4.4537976 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 12.2033 |
| 20 | x146_L20_parabolic | 0.4095037465 | 0.0931009604 | 0.03 | 23.119808 | 20.925407 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 12.1986 |
| 20 | x146_L20_power7 | 0.2984911332 | 0.06786216587 | 0.03 | 1.3970047 | 0.85009474 | n/a | 未定常 (warmup_lt_2_ftt;fewer_than_8_complete_ftt_blocks) | 14.722 |
| 20 | x146_L20_production_repeat | 0.2707864514 | 0.06156348729 | 0.03 | 9.7163828 | 7.8043294 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 14.335 |
| 30 | x146_L30_production | 0.06734228992 | 0.03444821158 | 0.02 | 17.810721 | 19.399778 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 35.5077 |
| 30 | x146_L30_uniform | 0.06736232375 | 0.03445845967 | 0.02 | 17.758433 | 19.201502 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 32.9773 |
| 30 | x146_L30_parabolic | 0.07144180142 | 0.03654527183 | 0.02 | 5.6423997 | 52.624964 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 36.506 |
| 30 | x146_L30_power7 | 0.0686519425 | 0.03511815003 | 0.02 | 12.290544 | 27.80183 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 37.8892 |
| 30 | x146_L30_production_repeat | 0.06734228992 | 0.03444821158 | 0.02 | 17.810721 | 19.399778 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 32.1342 |

## Profile-shape comparisons

The early and tail windows are the first and last 20% of the 60 post-warmup samples. Percentages use the full post-warmup uniform-arm mean as the denominator. The decay ratio is tail absolute difference divided by early absolute difference.

| L | profile | early abs diff % | tail abs diff % | decay ratio | signed tail % | tail >2% | persistent | classification |
|---:|:---|---:|---:|---:|---:|:---:|:---:|:---|
| 20 | parabolic | 60.519448 | 77.782779 | 1.2852526 | 77.782779 | True | True | NON_NEGLIGIBLE_MICRO |
| 20 | power7 | 14.518495 | 11.527637 | 0.79399672 | 11.527637 | True | False | NON_NEGLIGIBLE_MICRO |
| 30 | parabolic | 118.88864 | 19.273497 | 0.16211386 | -18.609712 | True | False | NON_NEGLIGIBLE_MICRO |
| 30 | power7 | 24.836599 | 4.4013625 | 0.17721277 | -3.5553617 | True | False | NON_NEGLIGIBLE_MICRO |

## Adjudication

- Maximum tail absolute difference: **77.782779%**.
- Maximum late/early decay ratio: **1.2852526**.
- Tail differences above 2%: **4/4**.
- Persistent differences (ratio >=0.8 and early >0.1%): **1/4**.
- Baseline repeats bitwise identical: **2/2**.

## Error judgment and limitations

The predeclared micro-scale rule is applied without adjustment. A supported result means only that inlet-profile shape is not negligible in these 80-step Re=1000 runs; it is not a main-anchor error bound. A falsified result means only that the micro differences are below the predeclared thresholds; it does not establish main-anchor negligibility.

Physical C_T error against the frozen AFF-1 anchor is **not evaluated**: these runs use Re=1000, fewer than two domain flow-throughs, and no experimental reference at this condition. The answer to “within 3%?” is therefore **not evaluated**, not passed.

No remote compute, GPU compute, grid-convergence study, or independent second-model verification was performed. Status: **待独立复核**.
