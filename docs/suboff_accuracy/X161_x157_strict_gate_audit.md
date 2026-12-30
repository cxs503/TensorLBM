# X161 — adversarial audit of the X157 strict evidence gate

## Scope, identity, and independence

Target commit: `9bc1e908241c74c92b37922878724eec919afad9`.
The review reconstructs the X157 evidence and canonical-case acceptance paths, then executes predeclared type mutations and canonical injection. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.

No solver or remote job is used. This is a static correctness and evidence-contract audit, not a stationarity or physical-accuracy result.

## Predeclared evidence type mutations

- X157 false accepts: **9/11**.
- X161 strict rejections: **11/11**.
- X161 legal controls accepted: **4/4**.

| mutation | X157 accepted | X161 accepted |
|---|---:|---:|
| summary_n_mutations_int_to_float | True | False |
| summary_n_cases_int_to_float | True | False |
| scope_solver_steps_int_to_false | True | False |
| scope_remote_jobs_int_to_false | True | False |
| scope_gpu_jobs_int_to_false | True | False |
| summary_node_hours_float_to_false | False | False |
| mutation_bool_to_int | True | False |
| control_bool_to_float | True | False |
| reference_samples_float_to_int | True | False |
| recompute_n_cases_int_to_float | True | False |
| summary_node_hours_signed_zero | False | False |

## Post-observation supplementary evidence probes

These probes were added after the two predeclared `summary.node_hours` mutations were observed to add an unknown key rather than coerce an existing value. They are exploratory and do not revise the preregistration.

- X157 supplementary false accepts: **2/2**.
- X161 supplementary strict rejections: **2/2**.

| supplementary mutation | X157 accepted | X161 accepted |
|---|---:|---:|
| scope_node_hours_float_to_false | True | False |
| scope_node_hours_signed_zero | True | False |

## Legal serialization controls

| control | X157 accepted | X161 accepted |
|---|---:|---:|
| unchanged | True | True |
| reversed_key_order | True | True |
| compact_separators | True | True |
| indent4 | True | True |

## Canonical-case injection replay

- X157 injection false accepts: **6/14**.
- X161 injection strict rejections: **14/14**.
- Prediction mismatches: **1**.

| semantic mutation | X157 outcome | X161 outcome |
|---|---|---|
| ct_normalization_missing_dynamic_pressure | correct_rejection | correct_rejection |
| ct_normalization_ambiguous_may | correct_rejection | correct_rejection |
| ct_normalization_undefined_analytic | correct_rejection | correct_rejection |
| ct_ref_normalization_no_conversion | correct_rejection | correct_rejection |
| ct_ref_normalization_ambiguous_may | correct_rejection | correct_rejection |
| ct_ref_normalization_missing_conversion_semantics | correct_rejection | correct_rejection |
| reference_conversion_factor_plus_1pct | correct_rejection | correct_rejection |
| summary_ct_over_cd_scaled_error_plus_1pct | false_accept | correct_rejection |
| summary_ct_over_cd_scaled_error_missing | correct_rejection | correct_rejection |
| summary_max_fx_summary_scaled_error_plus_1pct | false_accept | correct_rejection |
| grid_cell_count_coherent_wrong | false_accept | correct_rejection |
| fabricated_passing_check | false_accept | correct_rejection |
| ratio_check_detail_claims_wsa | false_accept | correct_rejection |
| summary_fx_last_scaled_error_plus_1pct | false_accept | correct_rejection |

## Post-observation supplementary canonical probes

These missing-field probes were added after the preregistered `ct_over_cd_scaled_error_missing` case was observed to be rejected by an explicit X157 check. They are exploratory and do not revise the preregistration.

- X157 supplementary false accepts: **2/2**.
- X161 supplementary strict rejections: **2/2**.

| supplementary injection | X157 outcome | X161 outcome |
|---|---|---|
| summary_max_fx_summary_scaled_error_missing | false_accept | correct_rejection |
| summary_fx_last_scaled_error_missing | false_accept | correct_rejection |

## Severity-ranked findings

### X161-F1 — high

X157 accepts all 11 predeclared bool/int, int/float, and signed-zero evidence mutations because Python dictionary equality coerces numeric and boolean types.

Remediation: Compare parsed evidence with exact JSON types and float.hex signed-zero semantics before accepting the Markdown companion.

### X161-F2 — high

X157 trusts the caller-supplied canonical_case; injecting the mutated case as canonical bypasses four summary and three embedded-check semantic mutations.

Remediation: Derive the canonical case from pinned target artifacts and reject any supplied canonical_case that is not semantically identical to that derivation.

### X161-F3 — info

Key order and whitespace-only JSON variants remain acceptable, so strict type checking need not reject harmless serialization changes.

Remediation: Retain format-insensitive parsing while enforcing exact JSON value types.

## Overstated claims

- The audit proves evidence-gate defects, not fabrication or physical inaccuracy of any simulated force.
- The X161 reference checker remains pending independent review and is not proof of engineering usability.
- No physical C_T accuracy, stationarity, or experimental-error claim is made by this static audit.

## Error judgment

The blocking defects are evidence-contract defects: X157 accepts 9/11 predeclared type mutations plus 2/2 supplementary probes, and 6/14 predeclared canonical-injection semantic mutations plus 2/2 supplementary probes. Physical C_T error versus the experiment is not evaluated, so the <3% accuracy question is not applicable.

## Limitations and checks not run

- No flow solver, field output, grid study, or remote computation was run.
- No different-model or human review was performed.
- Concurrency, permissions, rollback, and resource-exhaustion behavior were not tested.
- The full repository test suite was not run.

## Disposition

**Request changes** to the X157 evidence and canonical-case gates. Status: **待独立复核**.
