# DONE — implementation complete, pending independent verification — periodic AD strict gate rejects 12/12 mutations

## 1. Case and contract

The reviewed artifact is the periodic z-sharded D3Q19 automatic-differentiation probe. It uses small FP64 fields, a fully periodic domain, the gloo backend, and an unsharded rollout as the numerical reference. The legacy predicate trusts only the summary schema and boolean flags; it does not inspect rank records or recompute metrics.

Audited source commit: `6f0d078680e1ed48a36e43d2b95040d2cce70b72`.

| subject | SHA-256 |
|---|---|
| `src/tensorlbm/theme_adapp_1230_0009_37_periodic_distributed.py` | `2c75db4f20bee2a5a03455ba7c4a94e9f9e0c55285a0e433c15d47f64cbaff97` |
| `src/tensorlbm/gemm_step.py` | `fd8763830f4988ac32977605051014fd5ecd482b39ff3e084ae8e8c5ae683af6` |
| `src/tensorlbm/d3q19.py` | `c662d399ee6015af8939cdafeed1542559ffe69204828c8991692da9054ba970` |

## 2. Method

1. Run four real distributed controls: canonical two-rank, uneven three-rank, singleton six-rank, and one-step two-rank cases.
2. Bind each case to the source commit, numerical source hashes, and canonical rank hashes.
3. Rebuild the unsharded reference and reconstruct distributed final fields and gradients from the rank records.
4. Recompute all summary metrics and compare them with an absolute tolerance of 1e-12.
5. Apply twelve predeclared semantic mutations to a real legal observation and compare the legacy pass-only predicate with the strict gate.

## 3. Results

| quantity | measured | target |
|---|---:|---:|
| legal controls accepted | 4/4 | 4/4 |
| legacy false accepts | 12/12 | 12/12 |
| strict rejections | 12/12 | 12/12 |
| maximum recomputation absolute error | 0.000e+00 | <=1e-12 |

### Legal controls

| control | shape | steps | ranks | strict accepted | max abs error |
|---|---|---:|---:|---|---:|
| canonical_w2 | [6, 5, 7] | 3 | 2 | True | 0.000e+00 |
| uneven_w3 | [7, 5, 6] | 3 | 3 | True | 0.000e+00 |
| singleton_w6 | [6, 5, 7] | 3 | 6 | True | 0.000e+00 |
| one_step_w2 | [6, 5, 7] | 1 | 2 | True | 0.000e+00 |

### Mutation findings

| mutation | legacy accepted | strict accepted | strict reasons |
|---|---|---|---|
| metric_final_inflated | True | False | summary_metric_mismatch |
| metric_grad_f0_inflated | True | False | summary_metric_mismatch |
| metric_grad_tau_inflated | True | False | summary_metric_mismatch |
| metric_loss_inflated | True | False | summary_metric_mismatch |
| metric_direction_inflated | True | False | summary_metric_mismatch |
| metric_tau_inflated | True | False | summary_metric_mismatch |
| raw_ad_direction_shifted | True | False | raw_scalar_mismatch |
| raw_fd_tau_shifted | True | False | raw_scalar_mismatch |
| rank_final_shifted | True | False | summary_metric_mismatch, checks_mismatch |
| rank_grad_f0_shifted | True | False | summary_metric_mismatch, checks_mismatch |
| rank_grad_tau_shifted | True | False | summary_metric_mismatch, checks_mismatch |
| source_commit_forged | True | False | source_commit_mismatch |

## 4. Result figure

No field cloud map is produced because this is an evidence-contract audit rather than a physical field calculation. The progress report embeds a metric-deviation plot generated from the evidence JSON; the JSON remains the numerical source of truth.

## 5. Findings, limitations, and disposition

- **High severity, confirmed:** the legacy pass-only predicate accepts all twelve semantic mutations, including altered rank fields and gradients.
- **High severity, confirmed:** summary metrics and raw AD/FD scalars are not bound to rank records by the legacy artifact format.
- **Remediation:** downstream consumers should use the strict gate and retain the rank records plus source manifest.
- **Not run:** multi-node rendezvous, large grids, long rollouts, performance scaling, and physical drag accuracy. These are unknown/not_run, not passed.
- **Independence limitation:** the executor implemented and ran the audit; no separate reviewer or cross-model reproduction was available. Recomputation shares the probe's numerical primitives but independently reconstructs rank artifacts and metrics; it is not a clean-room solver implementation. Disposition: implementation complete, pending independent verification.

## 6. Error judgement

The reference is the repository's unsharded periodic rollout and its autograd/FD calculation, not an experimental drag baseline. The strict equivalence gate is 1e-12 for recomputed summary metrics. A physical `<3%` drag-accuracy judgement is **not applicable** to this evidence-contract task.

## 7. Reproduction

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m tensorlbm.theme_adapp_1230_1249_79_periodic_ad_evidence --check \
  --output docs/theme-adapp-1230-1249-79/evidence.json \
  --report docs/theme-adapp-1230-1249-79/REPORT.md
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_adapp_1230_1249_79_periodic_ad_evidence.py
```
