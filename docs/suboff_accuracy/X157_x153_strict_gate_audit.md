# X157 — adversarial audit of the X153 analytic-basis strict gate

## Scope, identity, and independence

Target commit: `122f49cde96c59560ee488a7d76d876379bf5c55`.
The review reconstructs the X153 acceptance path from source and archived raw forces, then executes predeclared semantic mutations. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.

No solver or remote job is used. This is a static correctness and evidence-contract audit, not a stationarity or physical-accuracy result.

## Reference basis

- Frozen WSA-basis reference: `0.0031420662705313055`.
- Analytic bare-hull area: `5.9915546911922384` m².
- Converted analytic-basis reference: `0.0031454462926544112`.
- Conversion factor `S_WSA/S_analytic`: `1.0010757322831814`.

## Independent four-case recomputation

| case | source hashes | strict repair valid | max physical coefficient rel. err. |
|---|---:|---:|---:|
| L12_rest | True | True | 0.000e+00 |
| L12_uniform | True | True | 1.913e-16 |
| L20_rest | True | True | 1.913e-16 |
| L20_uniform | True | True | 0.000e+00 |

- Source-hash matches: **4/4**.
- Maximum physical-coefficient relative difference: **1.913e-16**.

## Predeclared mutation replay

- X153 false accepts: **14/14**.
- X153 correct rejections: **0/14**.
- X153 uncaught crashes: **0/14**.
- X157 strict rejections: **14/14**.
- X157 legal controls accepted: **9/9**.

| mutation | X153 outcome | X157 strict rejected |
|---|---|---:|
| ct_normalization_missing_dynamic_pressure | false_accept | True |
| ct_normalization_ambiguous_may | false_accept | True |
| ct_normalization_undefined_analytic | false_accept | True |
| ct_ref_normalization_no_conversion | false_accept | True |
| ct_ref_normalization_ambiguous_may | false_accept | True |
| ct_ref_normalization_missing_conversion_semantics | false_accept | True |
| reference_conversion_factor_plus_1pct | false_accept | True |
| summary_ct_over_cd_scaled_error_plus_1pct | false_accept | True |
| summary_ct_over_cd_scaled_error_missing | false_accept | True |
| summary_max_fx_summary_scaled_error_plus_1pct | false_accept | True |
| grid_cell_count_coherent_wrong | false_accept | True |
| fabricated_passing_check | false_accept | True |
| ratio_check_detail_claims_wsa | false_accept | True |
| summary_fx_last_scaled_error_plus_1pct | false_accept | True |

## Legal controls

| control | X153 outcome | X157 accepted |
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

### X157-F1 — major

X153 accepts labels that omit the dynamic-pressure factor or contain no/may/undefined conversion ambiguity because it only searches for the S_analytic substring.

Remediation: Require the complete canonical C_T and C_T_ref label strings, including dynamic pressure and explicit WSA-to-analytic conversion semantics.

### X157-F2 — major

X153 accepts a reference_conversion_factor that is 1% wrong because the field is never read.

Remediation: When present, recompute S_WSA/S_analytic and require relative error <=1e-12.

### X157-F3 — major

X153 ignores ct_over_cd_scaled_error, max_fx_summary_scaled_error, and fx_last_scaled_error, so corrupted or missing summary evidence is accepted.

Remediation: Compare every canonical summary field to the independently repaired case while allowing only extra non-semantic metadata.

### X157-F4 — major

X153 accepts a coherently wrong grid-cell check, an appended fabricated passing check, and a ratio-check detail that claims WSA.

Remediation: Authenticate the canonical check-name set and compare all known check fields; reject duplicate, missing, or fabricated checks.

### X157-F5 — info

The underlying four-case physical coefficient migration remains reproducible from archived raw forces within floating-point roundoff.

Remediation: Retain the force-invariance regression tests and replace the fail-open semantic gate with the X157 reference gate.

## Overstated claims

- X153's 24/24 rejection of the X152 mutation list does not establish strictness outside that list.
- The X157 reference gate is an audit implementation and remains pending independent review; it is not proof of engineering usability.
- No physical C_T accuracy, stationarity, or experimental-error claim is made by this static audit.

## Error judgment

The physical coefficient migration is reproduced within floating-point roundoff. The blocking defects are in the X153 semantic gate: all 14 predeclared invalid mutations are accepted. Physical C_T error versus the experiment is not evaluated, so the <3% accuracy question is not applicable.

## Limitations and checks not run

- No flow-solver step or new force history was produced.
- Stationarity and the frozen three-part statistical gate were not assessed.
- No physical C_T error against the SUBOFF experiment was evaluated.
- No different-model or human review was performed; the reviewer shares the author's model family.
- No concurrency, permissions, rollback, or resource-exhaustion test was performed.
- The original text force files are not present in this repository snapshot; source hashes are compared between archived transcriptions.

## Disposition

**Request changes** to the X153 strict gate. Status: **待独立复核**.
