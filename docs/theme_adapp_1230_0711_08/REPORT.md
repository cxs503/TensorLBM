# theme-adapp-1230-0711-08 — AD/FD evidence gate adversarial audit

## 1. Case and contract

The subject is the merged seven-case reverse-mode AD/finite-difference harness. Its evidence contains raw FP64/FP32 method gradients and step sweeps plus derived comparisons, classifications, and summaries. The audit asks whether the legacy acceptance predicate can be fooled by changing derived or unrelated fields without changing the raw numerical records.

No physical drag baseline is used. The SUBOFF row is a micro-scale geometry-gradient contract case, not an engineering resistance prediction.

## 2. Predeclared experiment

- Decision: whether the legacy gate is admissible as the sole evidence acceptance gate.
- Alternatives: legacy derived-field checks versus a strict raw-record recomputation gate.
- Hypothesis: the legacy gate falsely accepts at least 16 of 20 predeclared mutations without crashing.
- Metrics: legacy false accepts/crashes, strict rejections, legal-control acceptances, recomputation error.
- Thresholds: 20/20 strict rejections, 4/4 legal controls accepted, real 7/7 cases accepted, pytest >=20.
- Controls: original, deep copy, reversed key order, and JSON roundtrip of the same real evidence.
- Confounders: no timing or performance claim; each mutation changes one semantic field.
- Stopping rule: any missed threshold is reported as INCONCLUSIVE/HONEST-FAIL without relaxing the gate.

## 3. Method

1. Rerun the real seven-case harness and bind the payload to the source commit and SHA-256 file hashes.
2. Recompute relative errors, FP32 roundoff bounds, classifications, best sweep steps, and summaries from raw records.
3. Apply the 20 predeclared mutations to a real legal observation.
4. Compare the legacy predicate with the strict gate and retain machine-readable results.

## 4. Results

| quantity | measured | gate |
|---|---:|---:|
| real cases strictly accepted | 7/7 | 7/7 |
| legal controls accepted | 4/4 | 4/4 |
| legacy false accepts | 20/20 | >=16/20 |
| legacy crashes | 0 | 0 |
| strict mutation rejections | 20/20 | 20/20 |

### Legacy false accepts by mutation

| mutation | legacy accepted | legacy crash | strict rejected | strict failure count |
|---|---:|---:|---:|---:|
| schema_mismatch | True | None | True | 1 |
| missing_preregistration | True | None | True | 1 |
| threshold_tamper | True | None | True | 1 |
| method_gradient_tamper | True | None | True | 55 |
| comparison_tamper | True | None | True | 1 |
| nan_comparison | True | None | True | 2 |
| negative_error | True | None | True | 2 |
| duplicate_case_key | True | None | True | 5 |
| missing_methods | True | None | True | 2 |
| missing_sweep | True | None | True | 3 |
| false_roundoff_cover | True | None | True | 2 |
| raw_mismatch_mislabeled | True | None | True | 1 |
| summary_tamper | True | None | True | 1 |
| nonfinite_method | True | None | True | 1 |
| wrong_dtype | True | None | True | 1 |
| wrong_h_rel | True | None | True | 1 |
| missing_environment | True | None | True | 1 |
| unknown_case_set | True | None | True | 8 |
| sweep_gradient_tamper | True | None | True | 1 |
| classification_unknown | True | None | True | 1 |

### Numerical evidence

| case | AD64/FD64 | AD32/FD64 | FD32/FD64 | raw AD32/FD32 | classification |
|---|---:|---:|---:|---:|---|
| analytic_well_conditioned | 7.064719e-13 | 2.649166e-08 | 6.724918e-06 | 6.698427e-06 | agreement |
| analytic_ill_conditioned | 1.049972e-08 | 1.314241e-09 | 6.638061e-02 | 6.638061e-02 | rounding_limited |
| d2q9_shear_wave_tau | 1.694458e-11 | 3.489861e-06 | 4.531185e-05 | 4.182214e-05 | agreement |
| d2q9_cavity_lid | 3.598729e-09 | 8.731815e-05 | 5.542827e-03 | 5.455985e-03 | rounding_limited |
| d3q19_gemm_tau | 8.841643e-12 | 3.612291e-07 | 6.962216e-05 | 6.926096e-05 | agreement |
| suboff_length | 3.720672e-08 | 3.145032e-07 | 6.663904e-04 | 6.660761e-04 | agreement |
| soft_occupancy_tau | 2.796142e-12 | 7.974406e-08 | 3.780871e-06 | 3.860615e-06 | agreement |

### Result figure

No field cloud map or comparison curve is generated because this is a backend evidence-contract audit rather than a physical field computation. The mutation table and strict JSON are the decision evidence; a PNG would not test the acceptance predicate.

## 5. Severity-ranked findings and disposition

1. **High — derived fields are not bound to raw methods.** Changing a method gradient or sweep record leaves the legacy decision unchanged, so evidence can disagree with its own numerical source.
2. **High — non-finite and negative comparisons fail open.** NaN comparisons bypass `>` checks; negative relative errors are accepted.
3. **High — classification is self-asserted.** A row can claim `rounding_limited` or `agreement` without satisfying the predeclared rule.
4. **Medium — registry, schema, environment, thresholds, and summary are unverified.** Duplicate or unknown case keys and tampered summaries are accepted.
5. **Medium — provenance is absent from the legacy contract.** The strict collector adds source commit and file-hash binding; the legacy evidence has no such binding.

Disposition: **request changes to the production evidence contract**. The strict reference gate rejects all predeclared mutations and accepts all legal controls, but the legacy harness was not modified by this audit. Independent review remains required.

## 6. Checks not run and limitations

- Production-resolution SUBOFF, experimental drag comparison, GPU execution, remote compute, and long-horizon gradient stability were not run.
- The FD64 reference is a numerical derivative from the same forward model, not an independent experimental reference except for the analytic controls.
- The executor implemented and ran the audit; no separate reviewer or cross-model reproduction was available.
- This software evidence does not replace legally required professional review or sign-off.

## 7. Error judgement

Every AD64/FD64 and AD32/FD64 deviation in the seven-case evidence is below 3%. The raw FP32 small-slope control is 6.638061% from FD64 and is explicitly roundoff-limited; it is not used as an AD correctness reference. No experimental baseline is available, so the SUBOFF engineering resistance question `<3%` is not applicable. Engineering acceptance remains pending independent verification.

## 8. Reproduction

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 tools/theme_adapp_1230_0711_08_ad_fd_evidence_audit.py --collect \
  --output docs/theme_adapp_1230_0711_08/evidence.json \
  --report docs/theme_adapp_1230_0711_08/REPORT.md
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 tools/theme_adapp_1230_0711_08_ad_fd_evidence_audit.py --check \
  docs/theme_adapp_1230_0711_08/evidence.json
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_adapp_1230_0711_08_ad_fd_evidence_audit.py
```

Audited source commit: `234ce825050edd908c314085748547686044881c`.
