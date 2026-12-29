# X109 — independent control-volume force observer audit

## Scope and independence

The production observer is compared with a scalar Python reference that uses an explicit lattice-velocity table and independent face traversal. No production momentum, streaming, or force helper is used by the reference. The audit is read-only with respect to production code and existing tests.

- Source commit: `486a1fd41661e22df2db116ab0fa4cff8fe26af1`
- Preregistration snapshot: `docs/suboff_accuracy/X109_prereg.json`
- Normalization declaration: `C_T = R_T / (0.5 rho U^2 S_wetted)`
- Valid matrix: 128/128 passed
- Pure-streaming ledger: 64/64 passed
- Contract probes: 32/32 matched the predeclared outcome

## Valid matrix

| dtype | max absolute error | tolerance | result |
|---|---:|---:|---|
| float64 | 6.272760e-15 | 1.000000e-12 | PASS |
| float32 | 0.000000e+00 | 1.000000e-06 | PASS |

Maximum production ledger residual `force - (import - change)` is 0.000000e+00.

## Pure-streaming conservation

Independent scalar streaming followed by the production observer gives zero body force in 64/64 cases. Maximum absolute force is 5.995204e-15 for float64 and 0.000000e+00 for float32.

## Contract probes

14 probes were rejected and 18 were accepted. 13 accepted inputs are classified as contract-hardening gaps: mixed dtypes, non-finite populations, non-floating populations, and control volumes with no owned fluid or solid on a CV face.

| probe | expected | observed | gap |
|---|---|---|---|
| population_rank_3 | rejected | rejected | False |
| unsupported_q20 | rejected | rejected | False |
| cv_wrong_shape | rejected | rejected | False |
| cv_float_dtype | rejected | rejected | False |
| cv_device_mismatch | rejected | rejected | False |
| unknown_periodic_axis | rejected | rejected | False |
| cv_touches_open_face | rejected | rejected | False |
| solid_wrong_shape | rejected | rejected | False |
| solid_float_dtype | rejected | rejected | False |
| solid_device_mismatch | rejected | rejected | False |
| old_new_shape_mismatch | rejected | rejected | False |
| old_post_shape_mismatch | rejected | rejected | False |
| new_device_mismatch | rejected | rejected | False |
| post_device_mismatch | rejected | rejected | False |
| new_dtype_mismatch | accepted | accepted | True |
| post_dtype_mismatch | accepted | accepted | True |
| old_nan | accepted | accepted | True |
| new_nan | accepted | accepted | True |
| post_nan | accepted | accepted | True |
| old_inf | accepted | accepted | True |
| new_inf | accepted | accepted | True |
| post_inf | accepted | accepted | True |
| integer_populations | accepted | accepted | True |
| float16_populations | accepted | accepted | True |
| complex_populations | accepted | accepted | True |
| empty_cv | accepted | accepted | False |
| duplicate_periodic_axis | accepted | accepted | False |
| list_periodic_axes | accepted | accepted | False |
| full_periodic_cv | accepted | accepted | False |
| single_cell_cv | accepted | accepted | False |
| all_solid_cv | accepted | accepted | True |
| solid_on_cv_face | accepted | accepted | True |

## Archived SUBOFF binding

All 4/4 archived runs satisfy `ct_cv = ct_cv_import - ct_cv_change` within 1e-12. The runner summary equals the full-series mean in 0/4 cases; the benchmark results already document the whole-series versus post-warmup distinction.

| run | samples | max abs residual | series mean | artifact Ct_cv | artifact - series |
|---|---:|---:|---:|---:|---:|
| S0-A1-G0 | 1200 | 1.776357e-15 | 7.814600e-02 | 1.118078e-01 | 3.366183e-02 |
| S0-A1 | 1200 | 8.881784e-16 | 1.076659e-01 | 7.815020e-02 | -2.951568e-02 |
| S0-A3 | 1200 | 6.661338e-16 | 1.064451e-01 | 7.492496e-02 | -3.152016e-02 |
| S0-A5 | 1200 | 4.440892e-16 | 9.648005e-02 | 3.587526e-02 | -6.060479e-02 |

## Severity-ranked findings

1. **No valid-input correctness defect observed.** All 128 scalar-reference comparisons and all 64 pure-streaming conservation cases pass the predeclared tolerances.
2. **Medium — non-finite inputs are accepted.** NaN and infinity propagate into the force ledger instead of failing closed. The production runner has a later finite-state check, but the observer API itself does not enforce the contract.
3. **Medium — mixed population dtypes are accepted.** Float32/float64 mixtures are silently promoted, so callers cannot infer a single precision contract from the API.
4. **Low — unsupported population dtypes are accepted.** Integer, float16, and complex tensors return ledgers even though they are outside the physical single-phase real-floating population contract.
5. **Low — physically degenerate CV/solid layouts are accepted.** An all-solid CV or a solid cell on a CV face returns a number without a diagnostic.

## Interpretation limits

- Micro tensor audits do not establish SUBOFF C_T accuracy or stationarity.
- The scalar reference shares the mathematical ledger definition but not the production implementation.
- Contract probes characterize the current public API; accepted non-finite or mixed-dtype inputs are hardening gaps, not evidence of a valid-run force error.
- Archived binding checks internal arithmetic only; it does not re-run the solver or validate the experimental reference.

## Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x109_control_volume_force_audit.py --out docs/suboff_accuracy/X109_control_volume_force_audit.json --md docs/suboff_accuracy/X109_control_volume_force_audit.md
PYTHONPATH=src python3 tools/suboff_accuracy/x109_control_volume_force_audit.py --check
PYTHONPATH=src pytest -q tools/suboff_accuracy/x109_test_control_volume_force_audit.py
```

Independent review remains pending.
