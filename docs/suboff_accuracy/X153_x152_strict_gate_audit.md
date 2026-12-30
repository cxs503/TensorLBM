# X153 — adversarial audit of the X152 analytic-basis strict gate

## Scope, identity, and independence

Target commit: `2282cba46c3a72da9d70ce3df7553ac4d74c3064`.
The review reconstructs the validation path from source, raw archived forces, the frozen reference inputs, and the committed X152 artifacts. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.

No solver or remote job is used. This is a static correctness and evidence-contract audit, not a stationarity or physical-accuracy result.

## Reference basis

- Frozen WSA-basis reference: `0.0031420662705313055`.
- Analytic bare-hull area: `5.9915546911922384` m².
- Converted analytic-basis reference: `0.0031454462926544112`.
- Conversion factor `S_WSA/S_analytic`: `1.0010757322831814`.

## Independent four-case recomputation

| case | source hashes | strict repair valid | max physical coefficient rel. err. | X152 partial repair strict errors |
|---|---:|---:|---:|---:|
| L12_rest | True | True | 5.516e-16 | 3 |
| L12_uniform | True | True | 2.154e-16 | 3 |
| L20_rest | True | True | 2.086e-16 | 3 |
| L20_uniform | True | True | 1.913e-16 | 3 |

- Source-hash matches: **4/4**.
- Maximum physical-coefficient relative difference: **5.516e-16**.
- X152 partial repairs rejected by X153: **4/4**.

## Predeclared mutation replay

- X152 false accepts: **23/24**.
- X152 correct rejections: **0/24**.
- X152 uncaught crashes: **1/24**.
- X153 strict rejections: **24/24**.
- X153 legal controls accepted: **8/8**.

| mutation | X152 outcome | X153 strict rejected |
|---|---|---:|
| ct_ref_wsa_plus_1pct | false_accept | True |
| ct_ref_wsa_missing | false_accept | True |
| ct_ref_analytic_plus_1pct | false_accept | True |
| ct_series_mean_plus_1pct | false_accept | True |
| cd_series_mean_plus_1pct | false_accept | True |
| cd_tail_plus_1pct | false_accept | True |
| pi_dl_area_coherent_plus_1pct | false_accept | True |
| dynamic_pressure_coherent_plus_1pct | false_accept | True |
| rho0_plus_1pct | false_accept | True |
| u_in_plus_1pct | false_accept | True |
| source_fx_sha256_mutated | false_accept | True |
| source_sres_sha256_mutated | false_accept | True |
| raw_fx_step_mutated | false_accept | True |
| tail_rows_coherent_change | false_accept | True |
| normalization_increase_pct_plus_1pct | false_accept | True |
| pi_dl_mislabel_bias_pct_plus_1pct | false_accept | True |
| area_ratio_pi_dl_over_analytic_plus_1pct | false_accept | True |
| area_ratio_pi_dl_over_wsa_plus_1pct | false_accept | True |
| anchor_error_is_diagnostic_only_false | false_accept | True |
| ct_normalization_contradictory_label | false_accept | True |
| ct_ref_normalization_contradictory_label | false_accept | True |
| checks_ct_over_cd_stale | false_accept | True |
| summary_n_pass_increment | false_accept | True |
| ct_ref_giant_integer | uncaught_crash (OverflowError) | True |

## Legal controls

| control | X153 accepted | X152 outcome |
|---|---:|---|
| fully_repaired_base | True | false_accept |
| reordered_coefficient_keys | True | false_accept |
| extra_top_level_metadata | True | false_accept |
| extra_coefficient_metadata | True | false_accept |
| explicit_dual_reference_fields | True | false_accept |
| reordered_checks | True | false_accept |
| extra_check_metadata | True | false_accept |
| extra_raw_fx_metadata | True | false_accept |

## Severity-ranked findings

### X153-F1 — major

X152 falsely accepts 23/24 predeclared semantic, provenance, geometric, dynamic-pressure, summary, and label mutations.

Remediation: Replace the partial checker with a validator that recomputes every coefficient and derived field from archived raw force, rho0, u_in, hull length, canonical areas, frozen reference, and source metadata.

### X153-F2 — major

X152 raises an uncaught OverflowError for a giant JSON integer instead of returning a fail-closed verdict.

Remediation: Catch numeric overflow at the scalar boundary and return a validation error.

### X153-F3 — major

The X152 repaired legal control is still not fully repaired: all four cases retain the ambiguous normalization_increase_pct value and the stale WSA-basis C_T/C_D check.

Remediation: Recompute normalization_increase_pct as 100*(S_WSA/S_analytic-1), update the embedded C_T/C_D check to the analytic-area ratio, and validate both.

### X153-F4 — info

The physical coefficient migration is independently reproduced within floating-point roundoff; the defects are in evidence validation and derived-field semantics.

Remediation: Retain the force-invariance regression tests and add the stricter X153 gate.

## Overstated claims

- X152's 16/16 mutation result is reproducible but does not establish strictness outside its own mutation list.
- X152's repaired legal control is accepted by X152 but still contains stale and ambiguous derived fields.
- No physical C_T accuracy or stationarity claim is made by this audit.

## Error judgment

The physical coefficient migration is reproduced within floating-point roundoff. The blocking defects are in the evidence gate: 23 invalid mutations are accepted, one numeric input crashes the gate, and the X152 repaired legal control retains stale fields. Physical C_T error versus the experiment is not evaluated.

## Limitations and checks not run

- No flow-solver step or new force history was produced.
- Stationarity and the frozen three-part statistical gate were not assessed.
- No physical C_T error against the SUBOFF experiment was evaluated.
- No different-model or human review was performed; the reviewer shares the author's model family.
- No concurrency, permissions, rollback, or resource-exhaustion test was performed.
- Archived source-file hashes were compared to the X48 transcription; the original text files are not present in this repository snapshot.

## Disposition

**Request changes** to the X152 strict gate. Status: **待独立复核**.
