# X56 — step-size and tail-window robustness of SUBOFF drag sensitivities

## Scope and decision

The decision is whether the earlier T12 ranking of drag sensitivities is robust enough to guide optimization. The alternatives are (a) a stable physical ranking and (b) a ranking confounded by one-sided differencing, finite-difference step, tail window, or voxelized geometry. The experiment changes only one parameter at a time and uses the production D3Q19 fast path with the X19 variant-aware wetted-area denominator.

All runs are deterministic local CPU micro-smokes: L=12/20, 60 steps, P=1, 2 threads, uniform initial field, zero warm-up. They are not stationary and are not compared with the experimental C_T anchor. Only total force is used.

## Predeclared design

- Primary metric: central log elasticity `E = (ln C_T+ - ln C_T-)/(2h)` for h = 1%, 5%, 10%.
- Secondary metrics: linear central elasticity and both one-sided elasticities.
- Windows: last1, tail20, tail50; 2 lengths × 7 parameters × 3 steps × 3 windows = 126 primary elasticities.
- Sensitivity rule: relative spread >20% across the nine h/window values at one length, or any sign flip.
- Ranking rule: descending |E| within each length/window/h combination; 18 combinations total.
- Controls: baseline repeated before and after each shuffled perturbation block; three perturbation specs repeated once per length.
- Stopping rule: fixed 100 runs; no threshold tuning after inspecting results.

## X12 tail-sampler audit

X12 defaults give 17 logged samples and `max(1, n//10)` = 1 tail sample. The retained step is 400; therefore `fx_mean_tail` is the final logged force, not a multi-sample tail mean.

## Repeatability

Baseline maximum absolute history difference: 0. Repeated-perturbation maximum absolute history difference: 0. All repeats bitwise identical: True.

## Preregistration verdict

Confirmed: H1_tail_single_sample, H4_repeat_bitwise. Falsified: H2_sensitive_count_ge_3, H3_eps_first_le_17. The registered acceptance criterion of at least three sensitive parameters is not met; this is reported as a negative result rather than by changing the threshold.

## Sensitivity summary

| L | parameter | min E | max E | relative spread | sign flip | sensitive |
|---:|---|---:|---:|---:|:---:|:---:|
| 12 | u_in | -0.94663484 | -0.92197234 | 0.0264266 | no | no |
| 12 | re | -0.019861627 | -0.016997234 | 0.152148 | no | no |
| 12 | eps | 2.2839971 | 2.3406705 | 0.0245536 | no | no |
| 12 | r_over_l | -0.8387172 | -0.8197016 | 0.0229752 | no | no |
| 12 | l_over_d_mult | 0.38406597 | 0.40962707 | 0.0641488 | no | no |
| 12 | nose_len_mult | 0.041542167 | 0.042647962 | 0.0261823 | no | no |
| 12 | stern_len_mult | 0.10777343 | 0.10924503 | 0.0135445 | no | no |
| 20 | u_in | -0.94200682 | -0.91321267 | 0.0310515 | no | no |
| 20 | re | -0.046951856 | -0.031397324 | 0.405911 | no | yes |
| 20 | eps | 1.9834817 | 2.0252387 | 0.0208888 | no | no |
| 20 | r_over_l | -0.75404568 | -0.7391771 | 0.0199043 | no | no |
| 20 | l_over_d_mult | 0.4534106 | 0.46138983 | 0.017433 | no | no |
| 20 | nose_len_mult | 0.035764035 | 0.036909959 | 0.0315916 | no | no |
| 20 | stern_len_mult | 0.094377194 | 0.10046266 | 0.0620322 | no | no |

Pooled sensitive parameters: 1/7 (re).

## Ranking robustness

`eps` ranks first in 18/18 length/window/h combinations.

| L | window | h | ranking by |E| | eps rank |
|---:|---|---:|---|---:|
| 12 | last1 | 0.01 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 12 | last1 | 0.05 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 12 | last1 | 0.10 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 12 | tail20 | 0.01 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 12 | tail20 | 0.05 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 12 | tail20 | 0.10 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 12 | tail50 | 0.01 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 12 | tail50 | 0.05 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 12 | tail50 | 0.10 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 20 | last1 | 0.01 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > re > nose_len_mult | 1 |
| 20 | last1 | 0.05 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > re > nose_len_mult | 1 |
| 20 | last1 | 0.10 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > re > nose_len_mult | 1 |
| 20 | tail20 | 0.01 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 20 | tail20 | 0.05 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 20 | tail20 | 0.10 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > re > nose_len_mult | 1 |
| 20 | tail50 | 0.01 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 20 | tail50 | 0.05 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |
| 20 | tail50 | 0.10 | eps > u_in > r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult > re | 1 |

## Interpretation and limitations

The micro-runs are deliberately too short for stationarity. The elasticities are diagnostics of numerical sensitivity and window/step robustness, not validated physical C_T sensitivities. Voxelized soft geometry can respond discontinuously to a parameter step even when the analytic area is smooth. No pressure/friction decomposition is used. Independent review remains pending.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x56_sensitivity_robustness.py --out docs/suboff_accuracy/X56_sensitivity_robustness.json --markdown docs/suboff_accuracy/X56_sensitivity_robustness.md
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x56_sensitivity_robustness.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x56_test_sensitivity_robustness.py
```
