# X160 — adversarial audit of the X157 strict evidence gate

## Scope, identity, and independence

Target commit: `9bc1e908241c74c92b37922878724eec919afad9`.
The review reconstructs the X157 acceptance path from source and archived evidence, then executes predeclared API, type, and preregistration mutations. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.

No solver or remote job is used. This is a static correctness and evidence-contract audit, not a stationarity or physical-accuracy result.

## Reference basis

- Frozen WSA-basis reference: `0.0031420662705313055`.
- Converted analytic-basis reference: `0.0031454462926544112`.
- Analytic bare-hull area: `5.9915546911922384` m².
- WSA-to-analytic conversion factor: `1.0010757322831814`.

## Predeclared mutation replay

- X157 false accepts: **15/15**.
- X157 correct rejections: **0/15**.
- X157 uncaught crashes: **0/15**.
- X160 strict rejections: **15/15**.
- X160 false accepts: **0/15**.
- X160 legal controls accepted: **9/9**.
- Original X157 evidence accepted: **1/1**.

| group | mutation | X157 outcome | X160 outcome |
|---|---|---|---|
| canonical_case_injection | canonical_injection_summary_ct_over_cd_scaled_error | false_accept | correct_rejection |
| canonical_case_injection | canonical_injection_fabricated_passing_check | false_accept | correct_rejection |
| canonical_case_injection | canonical_injection_grid_cell_count_coherent_wrong | false_accept | correct_rejection |
| canonical_case_injection | canonical_injection_ratio_detail_claims_wsa | false_accept | correct_rejection |
| canonical_case_injection | canonical_injection_summary_fx_last_scaled_error | false_accept | correct_rejection |
| evidence_type_coercion | evidence_n_mutations_int_to_float | false_accept | correct_rejection |
| evidence_type_coercion | evidence_solver_steps_zero_to_false | false_accept | correct_rejection |
| evidence_type_coercion | evidence_physical_claim_false_to_zero | false_accept | correct_rejection |
| evidence_type_coercion | evidence_node_hours_zero_to_false | false_accept | correct_rejection |
| evidence_type_coercion | evidence_remote_jobs_zero_to_false | false_accept | correct_rejection |
| prereg_semantic_drift | prereg_wrong_lane | false_accept | correct_rejection |
| prereg_semantic_drift | prereg_wrong_kind_target | false_accept | correct_rejection |
| prereg_semantic_drift | prereg_empty_hypothesis | false_accept | correct_rejection |
| prereg_semantic_drift | prereg_missing_prediction_fields | false_accept | correct_rejection |
| prereg_semantic_drift | prereg_non_utc_created_at | false_accept | correct_rejection |

## Legal controls

| control | X157 outcome | X160 accepted |
|---|---|---:|
| fully_repaired_base | false_accept | True |
| reordered_coefficient_keys | false_accept | True |
| extra_top_level_metadata | false_accept | True |
| extra_coefficient_metadata | false_accept | True |
| explicit_dual_reference_fields | false_accept | True |
| reordered_checks | false_accept | True |
| extra_check_metadata | false_accept | True |
| extra_raw_fx_metadata | false_accept | True |
| extra_summary_metadata | false_accept | True |

## Severity-ranked findings

### X160-F1 — major

X157 accepts a caller-supplied canonical_case and compares the mutated case against itself, disabling canonical summary/check authentication for all five predeclared injections.

Remediation: Remove the public canonical_case escape hatch or ignore caller values and always derive the canonical case from the pinned target commit and archived source.

### X160-F2 — major

X157 check_evidence uses ordinary Python equality, so int-to-float and bool/int coercions preserve acceptance even though the archived evidence type changed.

Remediation: Compare parsed evidence with a recursive type-strict comparator that rejects bool/int and int/float changes while remaining insensitive to object key order.

### X160-F3 — major

X157 hashes the current preregistration file without pinning or validating the registered prediction; five semantically invalid preregistrations pass after evidence regeneration.

Remediation: Pin the committed preregistration hash and validate lane, kind, target, hypothesis, prediction fields, planned runs, and UTC timestamp before accepting evidence.

### X160-F4 — info

The original X157 evidence and all nine legal case controls remain accepted by the X160 strict wrapper; no physical coefficient migration was changed.

Remediation: Retain the original evidence and legal controls as regression fixtures for the stricter gate.

## Overstated claims

- X157's 14/14 rejection of the X153 mutation list and 9/9 legal controls do not establish strictness outside those paths.
- The X160 wrapper is an audit implementation and remains pending independent review; it is not proof of engineering usability.
- No physical C_T accuracy, stationarity, or experimental-error claim is made by this static gate audit.

## Error judgment

The original X157 evidence and all nine legal controls remain accepted, while all 15 predeclared invalid mutations are rejected by X160. The blocking defects are in the X157 gate: caller-injected canonical references, evidence type coercion, and preregistration semantic drift are all accepted. Physical C_T error versus the experiment is not evaluated, so the <3% accuracy question is not applicable.

## Limitations and checks not run

- No flow-solver step or new force history was produced.
- Stationarity and the frozen three-part statistical gate were not assessed.
- No physical C_T error against the SUBOFF experiment was evaluated.
- No different-model or human review was performed; the reviewer shares the author's model family.
- No concurrency, permissions, rollback, or resource-exhaustion test was performed.
- The original text force files are not present in this repository snapshot; source hashes are compared between archived transcriptions.

## Disposition

**Request changes** to the X157 strict gate. Status: **待独立复核**.
