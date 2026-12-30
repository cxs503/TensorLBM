# X239 — type-sensitive residual audit of the X88 evidence gate

## Case and contract

X82 bootstraps 100 archived X56 micro-runs (L=12/20, 60 steps, all non-stationary) into 126 elasticity rows and 36 groups. X88 is the strict evidence gate for that bundle. The audited contract is JSON type sensitivity: `false`, `0`, and `0.0` are distinct even though Python compares the latter two as equal.

## Method

- Rebuild the canonical X82 evidence with the real generator and replay the real X88 validator.
- Apply twelve predeclared single-leaf type mutations that preserve Python equality.
- Compare the same objects with a separate recursive comparator requiring exact JSON types and float bits.
- Independently reconstruct 126 elasticity rows and the exact 36-group key set.
- Accept six serialization-only controls: indentation, key order, ASCII escaping, newlines, CRLF, and top-level key reversal.
- No solver step or remote job is used; no physical C_T is claimed.

## Results

| metric | result |
|---|---:|
| X88 baseline accepted | True |
| X239 baseline accepted | True |
| X88 type-mutation false accepts | 12/12 |
| X239 type-mutation rejections | 12/12 |
| unexpected crashes | 0 |
| legal serialization controls accepted | 6/6 |
| independently reconstructed elasticity rows | 126/126 |
| exact group keys | 36/36 |
| maximum elasticity relative difference | 0.000e+00 |
| maximum raw-history relative difference | 4.621e-16 |

## Mutation matrix

| ID | mutation | X88 accepted | X239 rejected |
|---|---|---:|---:|
| M01_scope_solver_steps_bool | scope.solver_steps: int 0 -> bool false | True | True |
| M02_scope_remote_jobs_float | scope.remote_jobs: int 0 -> float 0.0 | True | True |
| M03_scope_gpu_jobs_bool | scope.gpu_jobs: int 0 -> bool false | True | True |
| M04_scope_valid_claim_int | scope.valid_C_T_claim: bool false -> int 0 | True | True |
| M05_method_replicates_float | method.replicates: int 2000 -> float 2000.0 | True | True |
| M06_source_run_count_float | source.run_count: int 100 -> float 100.0 | True | True |
| M07_source_nonstationary_float | source.nonstationary_run_count: int 100 -> float 100.0 | True | True |
| M08_h1_check_int | hypothesis_checks.H1_reproduction: bool true -> int 1 | True | True |
| M09_h4_check_int | hypothesis_checks.H4_zero_crossing: bool false -> int 0 | True | True |
| M10_reproduction_row_count_float | reproduction.row_count: int 126 -> float 126.0 | True | True |
| M11_summary_group_count_float | summary.primary_group_count: int 12 -> float 12.0 | True | True |
| M12_group_samples_float | groups[1].n_samples: int 30 -> float 30.0 | True | True |

## Legal controls

| control | X239 accepted |
|---|---:|
| indent_2 | True |
| sorted_compact | True |
| ascii_escaped | True |
| extra_newlines | True |
| crlf | True |
| reversed_top_level_keys | True |

## Findings

- **HIGH X239-F1** — X88 stable-payload comparison accepts JSON bool/int/float type substitutions because it uses Python equality. Evidence: M01-M07 and M10-M12 preserve X88 ok=true while changing one leaf type. Remediation: Compare every stable leaf with exact JSON type and float-bit sensitivity before accepting X82 evidence.
- **HIGH X239-F2** — X88 hypothesis_checks comparison accepts integer 0/1 in place of boolean false/true. Evidence: M08-M09 preserve X88 ok=true and the independent hypothesis truth values. Remediation: Require JSON booleans for hypothesis_checks and include them in recursive typed comparison.
- **MEDIUM X239-F3** — The X88 regression suite does not distinguish Python equality from JSON type equality. Evidence: All twelve predeclared type mutations pass the real X88 validator; the existing X88 tests remain unchanged. Remediation: Add type-mutation tests plus legal serialization controls; preserve existing numeric and provenance checks.

## Error judgment and limits

The independent elasticity and raw-history reconstruction errors are 0.000e+00 and 4.621e-16, below the predeclared 1e-12 evidence-consistency gate. The question "physical C_T error <3%?" is **not evaluated**: this audit produces no stationary solver result and no qualified experimental comparison.

## Checks not run

- No flow-solver step or force-history regeneration.
- No stationarity, grid-convergence, or experimental-anchor comparison.
- No remote or GPU job.
- No full-repository test suite.
- No different-model or human independent review.

## Independence limitations

- Same executor and working-tree context; no second model or human review.
- The real X88 validator is used as the target; the typed comparator is separately implemented but shares the archived inputs.

Disposition: REQUEST_CHANGES_TO_X88_TYPE_CONTRACT. Preserve the X82 numerical conclusions; add recursive type-sensitive comparison before production use. Pending independent review.
