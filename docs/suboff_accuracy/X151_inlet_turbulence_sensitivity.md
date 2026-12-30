# X151 — SUBOFF inlet turbulence-intensity sensitivity

**Adjudication: TRANSIENT_OR_PHASE_SENSITIVE_MICRO.** Inlet perturbations are detectable, but the predeclared intensity-dominance condition is not met.

## Scope and method

The production bare-hull runner is executed at L=20 and L=30 for 80 steps with Re=1000, u_in=0.06, D3Q19 BGK-Smagorinsky, and the production wall-model path. Four inlet treatments are compared: TI=0, TI=1%, TI=5%, and a TI=5% phase-reversed realization. A TI=0 repeat tests determinism at each grid.

Fluctuations are zero-mean and wall-compatible. Cross-plane velocities derive from a sine-series streamfunction, giving analytically zero divergence; streamwise fluctuations use sine modes. The total three-component RMS is normalized to the target TI at every step. The phase-reversed arm adds pi to every temporal phase, preserving RMS while changing the realization. Only incoming x- populations are replaced; outgoing x- populations remain unchanged.

C_T normalization: `C_T = F_x / (0.5 * rho * u_in^2 * S_analytic), rho=1; S_analytic is the production analytic bare-hull wetted area`. Every C_T is diagnostic and explicitly not stationary. The main-anchor experimental reference is not applicable at Re=1000.

## Geometry and flow-through gates

| L | Cb | Cb error % | L/D | L/D error % | D/L | D/L error % | domain FTT steps | pass |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 20 | 0.7919 | 1.0125 | 8.57 | 0 | 0.11668 | 0.05080315 | 666.66667 | True |
| 30 | 0.7919 | 1.0125 | 8.57 | 0 | 0.11668 | 0.05080315 | 1000 | True |

## Inlet operator contract

| L | arm | target TI | measured TI min | measured TI max | max TI rel err | max divergence | max wall-normal | contract |
|---:|:---|---:|---:|---:|---:|---:|---:|:---:|
| 20 | ti0 | 0 | 0 | 0 | 0 | 0 | 0 | True |
| 20 | ti1 | 0.01 | 0.01 | 0.01 | 3.46945e-16 | 0 | 0 | True |
| 20 | ti5 | 0.05 | 0.05 | 0.05 | 2.77556e-16 | 0 | 0 | True |
| 20 | ti5_phase_reversed | 0.05 | 0.05 | 0.05 | 1.38778e-16 | 0 | 0 | True |
| 30 | ti0 | 0 | 0 | 0 | 0 | 0 | 0 | True |
| 30 | ti1 | 0.01 | 0.01 | 0.01 | 3.46945e-16 | 0 | 0 | True |
| 30 | ti5 | 0.05 | 0.05 | 0.05 | 1.38778e-16 | 0 | 0 | True |
| 30 | ti5_phase_reversed | 0.05 | 0.05 | 0.05 | 4.16334e-16 | 0 | 0 | True |

## Production force histories

| L | arm | C_T mean | F_x mean | warmup FTT | half diff % | trend % | CI95 % | status | wall s |
|---:|:---|---:|---:|---:|---:|---:|---:|:---:|---:|
| 20 | x151_L20_ti0 | 0.2707864514 | 0.06156348729 | 0.03 | 9.7163828 | 7.8043294 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 12.2968 |
| 20 | x151_L20_ti1 | 0.2797500997 | 0.06360137894 | 0.03 | 9.540996 | 2.5943557 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 12.8829 |
| 20 | x151_L20_ti5 | 0.2830092913 | 0.0643423584 | 0.03 | 17.807163 | 5.38388 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 12.486 |
| 20 | x151_L20_ti5_phase_reversed | 0.2754846171 | 0.06263161851 | 0.03 | 3.2108665 | 12.942251 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 13.3971 |
| 20 | x151_L20_ti0_repeat | 0.2707864514 | 0.06156348729 | 0.03 | 9.7163828 | 7.8043294 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 12.3688 |
| 30 | x151_L30_ti0 | 0.06734228992 | 0.03444821158 | 0.02 | 17.810721 | 19.399778 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 31.8463 |
| 30 | x151_L30_ti1 | 0.06765918487 | 0.03461031572 | 0.02 | 20.710641 | 18.262912 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 37.3683 |
| 30 | x151_L30_ti5 | 0.06889968823 | 0.03524488164 | 0.02 | 32.330761 | 14.218321 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 37.0834 |
| 30 | x151_L30_ti5_phase_reversed | 0.06595426341 | 0.0337381818 | 0.02 | 2.7676987 | 23.393167 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 38.6776 |
| 30 | x151_L30_ti0_repeat | 0.06734228992 | 0.03444821158 | 0.02 | 17.810721 | 19.399778 | n/a | 未定常 (warmup_lt_2_ftt;split_or_trend_exceeds_threshold;fewer_than_8_complete_ftt_blocks) | 36.8862 |

## Turbulence-intensity comparisons

The early and tail windows are the first and last 20% of the 60 post-warmup samples. Percentages use the full post-warmup TI=0 mean as the denominator. The decay ratio is tail absolute difference divided by early absolute difference.

| L | arm | early abs diff % | tail abs diff % | decay ratio | signed tail % | tail >2% | persistent | classification |
|---:|:---|---:|---:|---:|---:|:---:|:---:|:---|
| 20 | ti1 | 7.1063033 | 5.4116776 | 0.76153204 | 4.7534325 | True | False | NON_NEGLIGIBLE_MICRO |
| 20 | ti5 | 29.803492 | 18.23919 | 0.61198165 | 3.5560907 | True | False | NON_NEGLIGIBLE_MICRO |
| 20 | ti5_phase_reversed | 26.529048 | 17.863689 | 0.67336337 | 6.9033103 | True | False | NON_NEGLIGIBLE_MICRO |
| 30 | ti1 | 4.4510595 | 7.1108102 | 1.5975545 | 3.3550765 | True | True | NON_NEGLIGIBLE_MICRO |
| 30 | ti5 | 21.942983 | 35.412246 | 1.61383 | 17.048387 | True | True | NON_NEGLIGIBLE_MICRO |
| 30 | ti5_phase_reversed | 21.111845 | 34.952074 | 1.655567 | -16.596782 | True | True | NON_NEGLIGIBLE_MICRO |

## Phase controls and linearity

| L | TI5 vs phase-reversed early % | tail % | decay ratio | TI1/TI5 tail ratio |
|---:|---:|---:|---:|---:|
| 20 | 55.371834 | 34.798454 | 0.62845045 | 0.29670602 |
| 30 | 43.960929 | 71.845157 | 1.6342957 | 0.20080088 |

## Adjudication

- Maximum tail absolute difference: **35.412246%**.
- Maximum late/early decay ratio: **1.655567**.
- Tail differences above 2%: **6/6**.
- Persistent differences (ratio >=0.8 and early >0.1%): **3/6**.
- Early detections above 0.1%: **6/6**.
- Tail detections above 0.1%: **6/6**.
- Phase-sensitive grid: **True**.
- Both TI=5% realizations detected early on both grids: **True**.
- Baseline repeats bitwise identical: **2/2**.

## Error judgment and limitations

The predeclared micro-scale rule is applied without adjustment. A supported result means only that inlet turbulence intensity is detectable under these 80-step Re=1000 conditions; it is not a main-anchor error bound. A transient or phase-sensitive result cannot be used as a steady drag bias. A falsified result means only that the micro differences are below the predeclared thresholds; it does not establish main-anchor negligibility.

Physical C_T error against the frozen AFF-1 anchor is **not evaluated**: these runs use Re=1000, fewer than two domain flow-throughs, and no experimental reference at this condition. The answer to “within 3%?” is therefore **not evaluated**, not passed.

No remote compute, GPU compute, grid-convergence study, or independent second-model verification was performed. Status: **待独立复核**.
