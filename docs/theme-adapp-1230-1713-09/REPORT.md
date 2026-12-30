# DONE — implementation complete, pending independent verification — X218 rejects 16/16 residual AD evidence mutations

## 1. Case and contract

The reviewed artifact is the strict evidence bundle for the periodic z-sharded D3Q19 automatic-differentiation probe. The preceding gate binds summary metrics to rank records, but this audit asks whether rank-local metadata, per-rank tau gradients, control identity, and archived findings remain semantically bound. The reference is the repository's unsharded periodic rollout, not an experimental drag baseline.

Audited source commit: `4fba527f5cd989cdb6e5969c20e2d992169498cb`.

| subject | SHA-256 |
|---|---|
| `src/tensorlbm/theme_adapp_1230_0009_37_periodic_distributed.py` | `2c75db4f20bee2a5a03455ba7c4a94e9f9e0c55285a0e433c15d47f64cbaff97` |
| `src/tensorlbm/gemm_step.py` | `84eef93a79191ba08e826ef917f256844a6631581a5dfa3d90d1ec43bcd08895` |
| `src/tensorlbm/d3q19.py` | `c662d399ee6015af8939cdafeed1542559ffe69204828c8991692da9054ba970` |
| `src/tensorlbm/theme_adapp_1230_1249_79_periodic_ad_evidence.py` | `3cbe380f06cad055d628b4fa3b658ba764ae7d74024e94890e20738ef1200579` |
| `src/tensorlbm/theme_adapp_1230_1713_09_periodic_ad_residual_audit.py` | `f59effc729ea632a16ce3dc2a831fe5fe80c697ae7091d80aa9d66843be3cedf` |

## 2. Method

1. Run the four real distributed controls from the preceding audit: two-rank canonical, uneven three-rank, singleton six-rank, and one-step two-rank.
2. Recompute summary metrics from rank records and independently recompute every rank's tau-gradient contribution using a per-cell-tau adjoint of the unsharded rollout.
3. Validate exact case, summary, rank, recomputation, command, environment, and control identity contracts; reject boolean/integer type confusion and non-canonical JSON values.
4. Apply sixteen predeclared residual mutations and compare the preceding strict gate with the cumulative gate.
5. Recompute archived findings and legal results instead of trusting their flags.

## 3. Computation results

| quantity | measured | target |
|---|---:|---:|
| legal controls accepted | 4/4 | 4/4 |
| preceding-gate false accepts | 16/16 | 16/16 |
| cumulative-gate rejections | 16/16 | 16/16 |
| maximum recomputation absolute error | 0.000e+00 | <=1e-12 |

### Per-rank tau-gradient recomputation

| control | max absolute error | tolerance |
|---|---:|---:|
| canonical_w2 | 4.063e-15 | 1e-12 |
| uneven_w3 | 1.346e-15 | 1e-12 |
| singleton_w6 | 2.449e-15 | 1e-12 |
| one_step_w2 | 3.532e-15 | 1e-12 |

### Residual mutation findings

| mutation | preceding gate accepted | cumulative gate accepted | cumulative reasons |
|---|---|---|---|
| rank_halo_forward_count | True | False | rank_0_halo_forward_calls_mismatch |
| rank_halo_backward_count | True | False | rank_0_halo_backward_calls_mismatch |
| rank_grad_tau_compensated | True | False | residual_rank_tau_max_error_mismatch, residual_rank_recorded_mismatch, residual_rank_abs_error_mismatch, residual_rank_recorded_mismatch, residual_rank_abs_error_mismatch |
| rank_boolean_ids | True | False | rank_0_id_mismatch, rank_0_plan_mismatch |
| returncode_boolean | True | False | returncode_not_integer_zero, return_codes_mismatch |
| rank_extra_key | True | False | rank_0_keys_mismatch |
| rank_extra_nan | True | False | rank_0_keys_mismatch, rank_0_noncanonical |
| environment_tamper | True | False | environment_mismatch |
| command_tamper | True | False | command_mismatch |
| recomputation_tamper | True | False | recomputation_reference_loss_mismatch |
| control_duplicated | True | False | control_uneven_w3:control_name_mismatch,control_config_mismatch, legal_results_mismatch |
| control_config_swapped | True | False | control_canonical_w2:control_name_mismatch,control_config_mismatch, control_one_step_w2:control_name_mismatch,control_config_mismatch, legal_results_mismatch |
| legal_results_tamper | True | False | legal_results_mismatch |
| finding_reasons_forged | True | False | finding_rank_halo_forward_count_reasons_mismatch |
| source_commit_forged | True | False | bundle_source_commit_manifest_mismatch, control_canonical_w2:source_commit_manifest_mismatch, control_uneven_w3:source_commit_manifest_mismatch, control_singleton_w6:source_commit_manifest_mismatch, control_one_step_w2:source_commit_manifest_mismatch, legal_results_mismatch |
| predeclared_target_tamper | True | False | predeclared_mismatch |

## 4. Result figure

No field cloud map is produced because this is an evidence-contract audit rather than a physical field calculation. The progress report embeds a mutation-deviation plot generated from the evidence JSON; the JSON remains the numerical source of truth.

## 5. Adversarial findings, limitations, and disposition

- **High severity, confirmed:** the preceding strict gate accepts compensated per-rank tau-gradient changes because it checks only the rank sum.
- **High severity, confirmed:** rank halo counters, boolean/integer identifiers, extra rank keys, runtime environment, command, and recomputation metadata are not fully bound.
- **High severity, confirmed:** duplicated or swapped legal controls and forged archived findings/legal results can pass the preceding bundle gate.
- **Medium severity, confirmed:** a syntactically valid but nonexistent source commit is accepted unless commit blobs are checked against the source manifest.
- **Remediation:** use the cumulative gate, retain raw rank records, and verify commit blobs, exact schemas, per-rank tau contributions, control identity, and finding recomputation.
- **Checks not run:** multi-node rendezvous, large grids, long rollouts, performance scaling, nonperiodic boundaries, and physical drag accuracy. These are unknown/not_run, not passed.
- **Independence limitation:** the executor implemented and ran the audit. The per-rank tau check uses a separately written per-cell-tau adjoint but shares the repository's collision/streaming primitives; it is not a clean-room solver. Disposition: implementation complete, pending independent verification.

## 6. Error judgement

The numerical reference is the repository's unsharded periodic rollout and its autograd/FD calculation. The cumulative equivalence tolerance is 1e-12 for recomputed metrics and per-rank tau contributions. A physical `<3%` drag-accuracy judgement is **not applicable** to this evidence-contract task.

## 7. Reproduction

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m tensorlbm.theme_adapp_1230_1713_09_periodic_ad_residual_audit --check \
  --output docs/theme-adapp-1230-1713-09/evidence.json \
  --report docs/theme-adapp-1230-1713-09/REPORT.md
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_adapp_1230_1713_09_periodic_ad_residual_audit.py
```
