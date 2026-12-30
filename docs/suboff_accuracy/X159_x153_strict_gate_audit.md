# X159 — adversarial audit of the X153 strict evidence gate

## Scope and identity

Target commit: `2282cba46c3a72da9d70ce3df7553ac4d74c3064`.
The review reconstructs the X153 validation path from source, raw archived forces, the frozen reference inputs, and the committed X153 artifacts. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.

No solver or remote job is used. This is a static evidence-contract audit, not a physical-accuracy result.

## Committed evidence reproducibility

- X153 default `--check` return code: `1`.
- Current prereg SHA-256: `01fd0caa206d91c31cb395e1e207e1c1e2c61bd98374c52e7ccfc9a63d57a630`.
- Archived prereg SHA-256: `08cbb73ba61afb68a560a871f3f8b75820a89bda9b3ed400e5c96cd0b2d48bcc`.
- Hash mismatch: `True`.

## Predeclared case mutations

- Mutation types: `14`; archived cases: `4`; runs: `56`.
- X153 false accepts: `56/56`.
- X153 correct rejections: `0/56`; uncaught crashes: `0/56`.
- X159 strict rejections: `56/56`.

| mutation | X153 false accepts | X159 strict rejections |
|---|---:|---:|
| drop_nonratio_check | 4/4 | 4/4 |
| forge_nonratio_check_actual | 4/4 | 4/4 |
| forge_nonratio_check_expected | 4/4 | 4/4 |
| rename_nonratio_check | 4/4 | 4/4 |
| forge_ratio_tolerance | 4/4 | 4/4 |
| drop_summary_ct_over_cd_scaled_error | 4/4 | 4/4 |
| forge_summary_ct_over_cd_scaled_error | 4/4 | 4/4 |
| forge_summary_fx_last_scaled_error | 4/4 | 4/4 |
| forge_summary_max_fx_summary_scaled_error | 4/4 | 4/4 |
| forge_summary_max_stdout_fx_scaled_error | 4/4 | 4/4 |
| forge_summary_coefficient_tolerance | 4/4 | 4/4 |
| forge_summary_history_tolerance | 4/4 | 4/4 |
| forge_summary_stdout_tolerance | 4/4 | 4/4 |
| raw_step_float_coercion | 4/4 | 4/4 |

## Legal controls

- Control types: `4`; runs: `16`; X159 accepts: `16/16`.

| control | X159 accepted |
|---|---:|
| fully_repaired_base | 4/4 |
| reordered_checks | 4/4 |
| extra_check_metadata | 4/4 |
| extra_top_level_metadata | 4/4 |

## Evidence type mutations

- X153 false accepts: `2/2`.
- X159 false accepts: `0/2`.

| mutation | path | X153 accepted | X159 accepted |
|---|---|---:|---:|
| bool_true_to_int | `['independent_recompute', 'cases', 0, 'source_hash_match']` | True | False |
| int_to_float | `['summary', 'n_cases']` | True | False |

## Severity-ranked findings

### X159-F1 — blocking

The committed X153 evidence is stale: its archived prereg hash does not match the current prereg, so the default --check returns 1.

Remediation: Regenerate the X153 evidence after the final prereg update and add a regression test that checks the committed default paths.

### X159-F2 — high

X153 accepts deletion or renaming of non-ratio checks and forged actual/expected/tolerance fields when pass remains true.

Remediation: Bind the complete check-name multiset and every source semantic field; validate the ratio tolerance explicitly.

### X159-F3 — high

X153 does not validate derived summary fields; forged scaled errors and tolerances, or a missing ct_over_cd_scaled_error, are accepted.

Remediation: Require and recompute or source-bind every summary field, including ct_over_cd_scaled_error.

### X159-F4 — medium

X153 accepts raw step and count type coercion because its typed equality treats int and float as equal; its evidence check also accepts true-to-int and int-to-float mutations.

Remediation: Use strict JSON type equality for counts, steps, booleans, and evidence comparison; reject non-finite overflow literals.

## Error judgment

No experimental C_T baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact reproduction of the stale committed evidence, predeclared mutation rejection, legal-control acceptance, and strict JSON type equality.

## Limitations and checks not run

- No solver step, force history, stationarity assessment, or physical C_T comparison was performed.
- No remote job, GPU job, concurrency, permission, rollback, or resource-exhaustion test was performed.
- No different-model or human independent review was performed.

## Overstated claims

- The 56 case mutations cover four archived cases but do not prove completeness against all possible evidence attacks.
- A strict evidence gate does not establish physical accuracy or engineering acceptance.

## Disposition

**Request changes** to the X153 strict gate and committed evidence. Status: **待独立复核**.
