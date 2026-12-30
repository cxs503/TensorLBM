# X139 — independent adversarial audit of the X136 strict evidence gate

## Scope and independence

Reviewed X136 commit `efa0416a7816`. The executor replayed the archived baseline and applied 31 new predeclared mutations covering numeric semantics, series integrity, source completeness, and bundle-path provenance. No solver step or remote job was used. A second model or external reviewer has not repeated this audit.

## Baseline reproduction

| metric | value |
|---|---:|
| source hashes matched | 89/89 |
| rows re-executed against committed evidence | 94/94 |
| rows independently pointer/arithmetic checked | 94/94 |
| maximum re-execution row relative error | 0.000e+00 |
| maximum independent relative error | 3.687e-15 |
| clean and valid-run controls accepted | True |

## New predeclared evidence mutations

| mutation | class | X136 accepted | X139 rejected |
|---|---|---:|---:|
| negative_ct | semantic_scalar | True | True |
| zero_ct | semantic_scalar | True | True |
| negative_re | semantic_scalar | True | True |
| zero_re | semantic_scalar | True | True |
| tau_below_half | semantic_scalar | True | True |
| negative_collision_nu | semantic_scalar | True | True |
| negative_lattice_speed | semantic_scalar | True | True |
| negative_hull_length | semantic_scalar | True | True |
| negative_steps | semantic_scalar | True | True |
| warmup_exceeds_steps | semantic_scalar | True | True |
| y_plus_mean_outside_bounds | semantic_scalar | True | True |
| y_plus_max_above_bound | semantic_scalar | True | True |
| y_plus_min_below_bound | semantic_scalar | True | True |
| rejected_fraction_above_one | semantic_scalar | True | True |
| observer_difference_negative | semantic_scalar | True | True |
| series_step_string | series_integrity | True | True |
| series_step_bool | series_integrity | True | True |
| series_duplicate_step | series_integrity | True | True |
| series_unsorted_step | series_integrity | True | True |
| series_missing_ct_sample | series_integrity | True | True |
| series_non_dict_sample | series_integrity | True | True |
| series_negative_ct | series_integrity | True | True |
| series_zero_ct | series_integrity | True | True |
| missing_results | source_completeness | True | True |
| renamed_results | source_completeness | True | True |
| missing_solver_run | source_completeness | True | True |
| results_replaced_by_directory | source_completeness | True | True |
| bundle_json_symlink | bundle_path_provenance | True | True |
| bundle_markdown_symlink | bundle_path_provenance | True | True |
| bundle_json_outside_root | bundle_path_provenance | True | True |
| bundle_markdown_outside_root | bundle_path_provenance | True | True |

X136 falsely accepted **31/31** new malformed-evidence mutations; the X139 strict reference rejected **31/31**.

## Severity-ranked findings

- **X139-F1 (high, blocking=True)**: X136 validates numeric type and finiteness but not physical semantics: nonpositive C_T/Re, tau<=0.5, negative flow/viscosity/step values, inconsistent warmup, out-of-range y+ statistics, and invalid fractions are accepted. Remediation: Apply concept-specific positivity, range, integer, tau, warmup, and y+ bound checks before building the report.
- **X139-F2 (high, blocking=True)**: X136 does not enforce series integrity: string/boolean steps, duplicate or decreasing steps, missing C_T samples, non-object samples, and nonpositive series C_T values are silently accepted or dropped. Remediation: Require every series sample to be an object with a positive total C_T and a positive numeric step/time; require strictly increasing step/time values.
- **X139-F3 (high, blocking=True)**: X136 has no source-completeness manifest: the required results file may be deleted, renamed, or replaced by a directory, and the last solver-run JSON may be deleted, while the repository gate still returns no errors. Remediation: Require the benchmark results file to be a regular file and require a nonempty regular-file solver-run set whenever that evidence directory exists.
- **X139-F4 (high, blocking=True)**: X136 validates bundle contents but not bundle path provenance: saved JSON/Markdown may be symbolic links or regular files outside the evidence root and still be accepted. Remediation: Require both bundle files to be regular, non-symlink files whose every path component remains inside the evidence root.

## Checks not run and limits

- No flow field, stationarity assessment, or physical C_T accuracy claim was produced.
- Concurrency, permissions, rollback, and large-allocation exhaustion were not tested.
- The clean control is synthetic and tests only the evidence contract; it is not physical evidence.
- Same-executor limitation: independent review remains pending.

## Disposition

**request_changes_to_X136_before_use_as_a_strict_evidence_gate**. Target gate pass: **False**; strict reference pass: **True**.
