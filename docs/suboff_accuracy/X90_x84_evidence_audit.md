# X90 independent X84 evidence-contract audit

## Scope and method

The audit recomputes all eight X84 periodic nested-AMR micro-cases (levels 1-4, float64/float32, 20 root steps) serially, validates the saved artifact against the frozen v1 contract, and requires exact field-wise equality after normalizing only the separately validated worker-count metadata. It then applies 24 predeclared semantic mutations and requires fail-closed rejection of every mutant.

No hull, force coefficient, experimental comparison, or remote job is used.

## Results

| check | result |
|---|---|
| untouched artifact valid | True |
| untouched artifact exact match | True |
| recomputed cases | 8 |
| steps per case | 20 |
| mutations rejected | 24/24 |
| mutations accepted | 0 |
| verifier crashes | 0 |
| overall pass | True |

## Mutation outcomes

| mutation | changed | rejected | crash | pass |
|---|---:|---:|---:|---:|
| schema | True | True | False | True |
| solver_scope | True | True | False | True |
| ct_scope | True | True | False | True |
| steps | True | True | False | True |
| workers | True | True | False | True |
| dtype_threshold | True | True | False | True |
| control_mass | True | True | False | True |
| control_momentum | True | True | False | True |
| control_mass_only_gate | True | True | False | True |
| control_momentum_gate | True | True | False | True |
| case_count | True | True | False | True |
| pass_count | True | True | False | True |
| overall_pass | True | True | False | True |
| worst_drift | True | True | False | True |
| case_order | True | True | False | True |
| case_levels | True | True | False | True |
| case_dtype | True | True | False | True |
| case_pass | True | True | False | True |
| case_mass_drift | True | True | False | True |
| per_step_mass | True | True | False | True |
| per_step_momentum_drift | True | True | False | True |
| per_step_ledger | True | True | False | True |
| minimum_population | True | True | False | True |
| finite_flag | True | True | False | True |

## Traceability

- Artifact SHA-256: `fc50549353bea8ccbc6ded236184b991fd46704a394ef5251f59527a4290a5db`
- Artifact canonical SHA-256: `3249539bc8bb84b037b51684ce061703b7d2e0bc8f66cff06c70741b63d20a46`
- Recomputed canonical SHA-256: `3249539bc8bb84b037b51684ce061703b7d2e0bc8f66cff06c70741b63d20a46`

## Limitations

- The audit recomputes with the current X84 tool and runtime sources; source hashes are recorded for traceability.
- Numerical recomputation is serial for determinism; the artifact's worker count is validated against the frozen contract and normalized only for field-wise comparison.
- Equality is intentionally strict for this versioned v1 artifact and may require regeneration after legitimate source changes.
- This verifies evidence integrity and reproducibility, not SUBOFF physical accuracy or stationarity.

Status: **待独立复核**.
