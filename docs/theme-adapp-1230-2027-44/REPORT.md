# DONE — X251 audits periodic-AD nested contracts: 12/12 false accepts, 12/12 strict rejections

**Status: implementation complete, pending independent verification. No engineering-acceptance claim.**

## 1. Case introduction

The target is the periodic z-sharded automatic-differentiation evidence gate from `theme_adapp_1230_1713_09_periodic_ad_residual_audit`. Its four real controls cover two-rank canonical, uneven three-rank, singleton six-rank, and one-step two-rank rollouts. The audit question is whether nested Python equality and missing semantic bounds allow distorted evidence to enter the SUBOFF geometry/wall-parameter optimization chain.

## 2. Method

1. Run the preceding collector unchanged, or load its source-bound canonical bundle, to obtain real rank records.
2. Apply twelve predeclared single-concept mutations to the preceding bundle.
3. Evaluate the preceding default bundle gate and the cumulative X251 gate on each mutation.
4. Enforce exact summary keys, integer counts, boolean flags, nonnegative error quantities, and `0 < elapsed_s <= 120` seconds.
5. Recompute archived findings instead of trusting their flags.

## 3. Computation results

| quantity | measured | target |
|---|---:|---:|
| legal controls accepted | 4/4 | 4/4 |
| preceding-gate false accepts | 12/12 | 12/12 |
| cumulative-gate rejections | 12/12 | 12/12 |
| maximum recomputation absolute error | 0.000e+00 | <=1e-12 |

| mutation | preceding gate accepted | cumulative gate accepted | cumulative reason |
|---|---|---|---|
| summary_extra_key | True | False | target_summary_keys_mismatch |
| summary_float_counts | True | False | target_summary_count_type |
| predeclared_float_targets | True | False | target_predeclared_target_type |
| summary_max_negative_tiny | True | False | target_summary_max_error_negative |
| checks_int | True | False | control_canonical_w2:checks_not_boolean |
| legal_results_int | True | False | target_legal_result_not_boolean |
| elapsed_huge | True | False | control_canonical_w2:elapsed_above_limit |
| metric_negative_tiny | True | False | control_canonical_w2:negative_metric:distributed_final_rel_error |
| loss_spread_negative_tiny | True | False | control_canonical_w2:negative_metric:distributed_loss_spread |
| recompute_max_negative_tiny | True | False | control_canonical_w2:negative_recomputation:max_abs_error |
| residual_max_negative_tiny | True | False | control_canonical_w2:negative_residual:rank_grad_tau_max_abs_error |
| residual_abs_negative_tiny | True | False | control_canonical_w2:negative_residual:ranks[0].abs_error |

## 4. Result figure

No field cloud map is produced because this is a static evidence-contract audit rather than a physical field calculation. The progress report embeds a mutation plot generated from the evidence JSON; the JSON remains the numerical source of truth.

## 5. Notes and limitations

- The preceding gate's numerical recomputation remains in force; X251 adds nested type and semantic checks rather than replacing the rank/gradient evidence contract.
- Pilot deviation: `environment_gloo_int` was rejected by the preceding default gate during findings recomputation and was replaced before the main audit by `summary_max_negative_tiny`; thresholds and the twelve-mutation count are unchanged.
- The 120 s elapsed-time bound is the preceding collector's subprocess timeout, not a performance target.
- Checks not run: multi-node rendezvous, large grids, long rollouts, performance scaling, nonperiodic boundaries, and physical drag accuracy. These are unknown/not_run, not passed.
- The executor implemented and ran the audit. Independent review remains required.

## 6. Error judgement

The reference is the repository's real periodic rollout and the preceding gate's recomputed metrics. The cumulative equivalence tolerance remains 1e-12. A physical `<3%` drag-accuracy judgement is **not applicable** to this evidence-contract task.

## 7. Reproduction

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m tensorlbm.theme_adapp_1230_2027_44_periodic_ad_nested_audit --check \
  --target docs/theme-adapp-1230-2027-44/preceding_evidence.json \
  --output docs/theme-adapp-1230-2027-44/evidence.json \
  --report docs/theme-adapp-1230-2027-44/REPORT.md
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_adapp_1230_2027_44_periodic_ad_nested_audit.py
```
