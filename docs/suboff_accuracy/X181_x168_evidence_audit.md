# X181 — adversarial audit of the X168 stair-step evidence gate

## Scope and method

Target commit: `3d9c47011b0c54f2f6e3e6b4551898f58ac35103`. The audit independently recomputes C_T, stationarity, period-2 metrics, and the full analysis from the six raw force histories. It then applies 26 predeclared single-field or internally consistent mutations and compares X168 `--check` with the X181 strict gate.

No solver step or remote job is used. No physical C_T accuracy or experimental comparison is claimed.

## Severity-ranked findings

- **HIGH — Raw force history is not bound to run identity.** A consistent 2x scaling of all force samples and derived fields is accepted by X168 --check; only the frozen X181 value binding rejects it.
- **HIGH — Geometry normalization is not bound to the canonical geometry.** A consistent +1% r_over_l change with recomputed C_T and analysis is accepted by X168 --check.
- **HIGH — Solver summary and force-sign fields are unchecked.** Finite-flag, force, timing, sign, and sample-count mutations are accepted by X168 --check.
- **MEDIUM — Default reproduction has no raw-force binding.** Default force, timing, prior-reference, and internally consistent C_T mutations are accepted by X168 --check.
- **MEDIUM — Mutation-audit rows are not semantically validated.** Dropping all rows or flipping a row verdict leaves X168 --check at PASS when aggregate counts are unchanged.
- **MEDIUM — Several analysis fields are ignored by the gate.** Hard C_T, leave-one-out slopes, and maximum dense-tail change mutations are accepted by X168 --check.
- **MEDIUM — Source commit is syntax-checked but not bound.** An all-zero 40-hex source commit is accepted by X168 --check.
- **LOW — Resource metadata is only partially checked.** node_hours can be changed from 0 to 999 while X168 --check remains at PASS.

## Controlled mutation results

- X168 `--check` false-accepted **26/26** mutations.
- X181 strict gate rejected **26/26** mutations.
- X181 accepted **3/3** semantically identical legal controls.
- Maximum independent recomputation relative difference: **3.91e-13**.

| Mutation | Class | X168 accepts | X181 accepts | X181 rejection |
|---|---|---:|---:|---|
| source_commit_zeros | provenance | True | False | source commit is not bound to the X168 target commit |
| solver_finite_false | solver_summary | True | False | L20_eps1e-06: solver finite flag is not true |
| solver_fx_last_x2 | solver_summary | True | False | L20_eps1e-06: solver fx_last mismatch |
| solver_fx_tail_x2 | solver_summary | True | False | L20_eps1e-06: solver fx_mean_tail mismatch |
| solver_ms_per_step_x2 | solver_summary | True | False | evidence is not the frozen canonical X168 value |
| solver_wall_s_x2 | solver_summary | True | False | evidence is not the frozen canonical X168 value |
| force_sign_negative_count | force_observable | True | False | L20_eps1e-06: force-sign summary mismatch |
| force_sign_final_sign | force_observable | True | False | L20_eps1e-06: force-sign summary mismatch |
| x128_fx_used_x2 | force_observable | True | False | L20_eps1e-06: X128 fx_used mismatch |
| x128_tail_samples_99 | force_observable | True | False | L20_eps1e-06: X128 tail-sample count mismatch |
| dense_fx_mean_x2 | force_observable | True | False | L20_eps1e-06: dense fx_mean mismatch |
| dense_tail_samples_99 | force_observable | True | False | L20_eps1e-06: dense tail-sample count mismatch |
| grid_x_plus1 | geometry | True | False | L20_eps1e-06: grid is not bound to the canonical geometry |
| grid_y_plus1 | geometry | True | False | L20_eps1e-06: grid is not bound to the canonical geometry |
| node_hours_999 | resources | True | False | resource accounting mismatch |
| default_fx_tail_x2 | default_reproduction | True | False | evidence is not the frozen canonical X168 value |
| default_wall_999 | default_reproduction | True | False | evidence is not the frozen canonical X168 value |
| default_prior_x2 | default_reproduction | True | False | L20_eps0.5: default prior reference mismatch |
| default_ct_consistent | default_reproduction | True | False | evidence is not the frozen canonical X168 value |
| mutation_rows_drop | mutation_audit | True | False | array lengths differ |
| mutation_row_semantics | mutation_audit | True | False | scalar value differs |
| analysis_hard_ct_x2 | analysis | True | False | independent recomputation differs by 1 |
| analysis_leave_one_out_x2 | analysis | True | False | independent recomputation differs by 1 |
| analysis_max_dense_change_x2 | analysis | True | False | independent recomputation differs by 1 |
| force_scale_consistent | raw_force_consistency | True | False | evidence is not the frozen canonical X168 value |
| r_over_l_consistent | geometry_normalization_consistency | True | False | L20_eps1e-06: r_over_l is not bound to the canonical geometry |

## Independent recomputation

The independent implementation uses pure-Python least squares, block statistics, and correlation rather than X168's NumPy paths. It checks all six cases, 3000 force rows, the complete analysis object, solver/force summaries, and the stored mutation audit.

Maximum relative difference: **3.91e-13** (threshold 1e-12).

## Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x181_x168_evidence_audit.py --write
PYTHONPATH=src python3 tools/suboff_accuracy/x181_x168_evidence_audit.py --check
PYTHONPATH=src pytest -q tools/suboff_accuracy/x181_test_x168_evidence_audit.py
```

## Limitations and checks not run

- Same repository and same executor; no second model has reviewed this audit.
- The strict gate freezes one canonical X168 artifact by semantic SHA-256; it is not a general validator for future X168 schema versions.
- The X168 default-reproduction rows contain no raw force history, so X181 can bind them to the frozen artifact but cannot independently reconstruct them.
- Not run: full solver execution.
- Not run: remote or accelerated computation.
- Not run: primary experimental-document acquisition.
- Not run: independent human review.

## Reference qualification and safety

No physical C_T accuracy or experimental comparison is claimed; this audit checks evidence integrity only.

This evidence-integrity audit does not replace professional review or sign-off for safety-related marine engineering.

## Disposition

**request changes to the X168 evidence gate; retain the X128/H5 audit conclusion only with frozen raw-artifact binding and complete derived-field validation**. Status: pending independent review.
