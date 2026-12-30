# X142 — independent adversarial audit of the X139 strict evidence gate

## Scope and independence

Reviewed X139 commit `e755aa2072ea`. The executor independently recomputed source hashes and row arithmetic, re-executed the 31 archived X139 mutations, and applied 31 new predeclared mutations. No solver step or remote job was used. A second model or external reviewer has not repeated this audit.

## Baseline reproduction

| metric | value |
|---|---:|
| source hashes matched | 89/89 |
| rows independently compared | 94/94 |
| maximum row relative error | 0.000e+00 |
| committed X139 artifact tree errors | 0 |
| old X139 mutations reproduced | 31/31 |
| clean and valid-run controls accepted | True |

## New predeclared evidence mutations

| mutation | class | X139 accepted | X142 rejected |
|---|---|---:|---:|
| alias_warmup_exceeds_steps | alias_and_exact_integer | True | True |
| alias_steps_duplicate | alias_and_exact_integer | True | True |
| alias_warmup_equal_steps | alias_and_exact_integer | True | True |
| steps_warmup_uint53_overflow | alias_and_exact_integer | True | True |
| series_empty | series_contract | True | True |
| series_single_string_step | series_contract | True | True |
| series_single_missing_ct | series_contract | True | True |
| series_one_dict_plus_scalar | series_contract | True | True |
| series_two_dicts_missing_steps | series_contract | True | True |
| series_two_scalars | series_contract | True | True |
| series_step_fractional | series_contract | True | True |
| series_second_step_alias_invalid | series_contract | True | True |
| series_duplicate_step_alias | series_contract | True | True |
| series_single_bool_step | series_contract | True | True |
| y_plus_mean_below_min | internal_statistics | True | True |
| y_plus_max_below_min | internal_statistics | True | True |
| y_plus_max_below_mean | internal_statistics | True | True |
| warmup_equals_steps | internal_statistics | True | True |
| lattice_speed_above_quarter | physical_range | True | True |
| zero_steps_zero_warmup | physical_range | True | True |
| smagorinsky_cs_above_one | physical_range | True | True |
| case_string_length | anchor_type_semantics | True | True |
| case_string_speed | anchor_type_semantics | True | True |
| case_string_viscosity | anchor_type_semantics | True | True |
| sp0_string_reference | anchor_type_semantics | True | True |
| sp0_bool_reference | anchor_type_semantics | True | True |
| bundle_generated_utc_non_utc_offset | bundle_path_and_timezone | True | True |
| root_symlink | bundle_path_and_timezone | True | True |
| manifest_missing_listed_evidence | source_manifest | True | True |
| manifest_unlisted_evidence | source_manifest | True | True |
| manifest_missing | source_manifest | True | True |

X139 falsely accepted **31/31** new malformed-evidence mutations; the X142 strict reference rejected **31/31**.

## Severity-ranked findings

- **X142-F1 (high, blocking=True)**: X139 cross-field checks inspect only the first alias and convert step counts to binary64, so duplicate aliases and a warmup/steps pair above 2^53 evade exact integer validation. Remediation: Reject duplicate numeric-concept aliases and compare step counts as exact JSON integers before any float conversion.
- **X142-F2 (high, blocking=True)**: X139 recognizes a series only when at least two dictionaries and one step key are present, and it validates only the first step/time alias; empty, singleton, scalar, missing-step, fractional-step, and ambiguous series are accepted. Remediation: Validate every series-named list as a nonempty sequence of objects with exactly one positive total C_T and exactly one strictly increasing step/time field; require integer step/iteration fields.
- **X142-F3 (high, blocking=True)**: X139 checks y+ values only against declared bounds and only rejects warmup>steps, allowing min/mean/max contradictions and a zero-length sampling window. Remediation: Enforce min<=mean<=max and require 0<=warmup<steps with at least 20 percent of steps remaining for sampling.
- **X142-F4 (high, blocking=True)**: Required anchor files are only JSON-parsed; string and boolean values for length, speed, viscosity, and the frozen C_T reference are coerced by report generation and accepted. Remediation: Validate anchor conventions and the frozen reference as finite positive JSON numbers, explicitly rejecting booleans and strings.
- **X142-F5 (high, blocking=True)**: X139 has no source-completeness manifest for docs/evidence files, so deletion of listed evidence, addition of unlisted evidence, and removal of the manifest itself are all accepted. Remediation: Require a strict manifest and compare its unique relative regular-file set exactly against the scanned source set.
- **X142-F6 (medium, blocking=True)**: Bundle validation accepts non-UTC timezone offsets and an evidence root that is itself a symbolic link. Remediation: Require generated_utc to have zero UTC offset and reject a symlink evidence root before checking child paths.
- **X142-F7 (medium, blocking=True)**: Physical range checks are incomplete: lattice speed above the low-Mach necessary bound, zero-step runs, and Smagorinsky coefficients above one are accepted. Remediation: Require positive steps, lattice_speed<0.25, and 0<=smagorinsky_cs<=1 in addition to the existing positivity checks.

## Checks not run and limits

- No flow field, stationarity assessment, or physical C_T accuracy claim was produced.
- Concurrency, permissions, rollback, and large-allocation exhaustion were not tested.
- The clean control is synthetic and tests only the evidence contract; it is not physical evidence.
- The X142 strict reference adds a manifest and paired warmup contract; it is not a drop-in production validator.
- Same-executor limitation: independent review remains pending.

## Disposition

**request_changes_to_X139_before_use_as_a_strict_evidence_gate**. Target gate pass: **False**; strict reference pass: **True**.
