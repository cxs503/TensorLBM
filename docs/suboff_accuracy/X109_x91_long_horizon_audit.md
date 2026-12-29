# X109 — independent adversarial audit of X91 long-horizon nested-AMR evidence

## Scope and method

The audit reconstructs every derivable scalar from the embedded X91 artifact, checks preregistration and prose consistency, probes the archived initial-field speed norm and seed semantics, and reviews the existing tests. It performs **0 solver steps**, **0 remote jobs**, and makes no `C_T`, stationarity, or experimental-accuracy claim.

Reviewed source commits: artifact `094608ed778eb`, tool `7a83fe02b67d`. Full file SHA-256 values and the hash-bound source snapshot are recorded in the JSON evidence.

## Independent replay

| levels | dtype | max mass drift | final mass drift | ledger momentum resid | global momentum max | max component speed | pass | drift decreases |
|---:|---|---:|---:|---:|---:|---:|:---:|---:|
| 1 | float64 | 1.214570e-13 | 1.214570e-13 | 4.189103e-19 | 6.480030e-15 | 2.676401e-02 | True | 0 |
| 1 | float32 | 1.221647e-06 | 1.221647e-06 | 2.406137e-09 | 9.472963e-09 | 2.676405e-02 | False | 25 |
| 2 | float64 | 1.251908e-13 | 1.251908e-13 | 8.210704e-19 | 6.664488e-15 | 2.676451e-02 | True | 0 |
| 2 | float32 | 1.369134e-06 | 1.369134e-06 | 4.530469e-09 | 3.907934e-08 | 2.676449e-02 | False | 24 |
| 3 | float64 | 1.282656e-13 | 1.282656e-13 | 1.880140e-18 | 6.872109e-15 | 2.676458e-02 | True | 0 |
| 3 | float32 | 1.281034e-06 | 1.281034e-06 | 1.107732e-08 | 2.703528e-08 | 2.676455e-02 | False | 22 |
| 4 | float64 | 1.317798e-13 | 1.317798e-13 | 4.417100e-18 | 7.054851e-15 | 2.676461e-02 | True | 0 |
| 4 | float32 | 1.332465e-06 | 1.332465e-06 | 7.862705e-08 | 1.800493e-08 | 2.676462e-02 | False | 24 |

- Maximum relative replay difference: **0.000e+00**.
- Cases passing the stored gate: **4/8**.
- Float32 mass failures: **4/4**.
- Float32 ledger-momentum failures: **2/4**.
- Float32 global-momentum failures: **3/4**.
- Momentum-gate global false accepts: **1**.
- Nonmonotone float32 histories: **4/4**; decrease counts **[25, 24, 22, 24]**.
- Declared mutation gate: **39** cases (29 source + 10 evidence).

## Preregistration fidelity

- Preregistered root shape: **[12, 12, 14]**.
- Artifact root shape: **[8, 8, 8]**.
- Updates present: **False**.
- Classification: **exploratory; preregistered validation claim is not supported**.

## Initial-field probe

- Archived metric, maximum absolute component: **0.0265**.
- Independent Euclidean maximum: **0.028123587302**.
- Euclidean increase over component metric: **6.126745%**.
- Seed 23 equals seed 24: **True**.

## Severity-ranked findings

### F1 — high: Preregistration fidelity is broken

- Evidence: `{"artifact_job_metadata_present": false, "artifact_root_shape": [8, 8, 8], "classification": "exploratory; preregistered validation claim is not supported", "preregistered_remote_jobs": 0, "preregistered_root_shape": [12, 12, 14], "root_shape_matches": false, "updates_present": false}`
- Affected scope: All eight X91 long-horizon cases.
- Reproduction: Compare prereg hypothesis/distinguishing_experiment root shape 12x12x14 with artifact root_shape [8,8,8]; prereg has no updates array.
- Remediation: Append a dated prereg update describing the root-shape change and rerun, or relabel the existing run exploratory.

### F2 — high: The monotonic float32 drift claim is false

- Evidence: `{"cases": [{"decreases": 25, "levels": 1, "max_drop": 1.0274521129262668e-08}, {"decreases": 24, "levels": 2, "max_drop": 1.0692842845846715e-08}, {"decreases": 22, "levels": 3, "max_drop": 7.852753256048837e-09}, {"decreases": 24, "levels": 4, "max_drop": 9.553928236824308e-09}], "decrease_counts": [25, 24, 22, 24], "nonmonotone_cases": 4}`
- Affected scope: X91 markdown, findings, and commit conclusion.
- Reproduction: Count drift_history[i] < drift_history[i-1] for each float32 case.
- Remediation: Replace 'monotonically grows' with 'maximum occurs at step 200 but histories contain 22-25 decreases'; remove the unsupported random-rounding exclusion.

### F3 — high: The momentum gate accepts a globally nonconservative case

- Evidence: `{"false_accept_cases": [{"global_momentum_max": 3.907934487830908e-08, "ledger_resid_rel": 4.530469171435638e-09, "levels": 2}], "global_momentum_failures": 3, "ledger_momentum_failures": 2}`
- Affected scope: Momentum-conservation gate semantics.
- Reproduction: Compute abs(final_p - initial_p)/abs(initial_mass) from stored moments and compare with the 1e-8 gate.
- Remediation: Gate and report global momentum drift in addition to reflux-ledger residual; retain both metrics with distinct names.

### F4 — medium: The result table omits two momentum failures

- Evidence: `{"failed_levels": [3, 4], "float32_ledger_momentum_failures": 2, "prose_labels_all_float32_FAIL_mass_only": true}`
- Affected scope: X91 human-readable result table and summary.
- Reproduction: Read momentum_ok for levels 3 and 4 float32 and compare with the FAIL(质量) labels.
- Remediation: Label levels 3 and 4 as mass+momentum failures and state 2/4 ledger momentum failures explicitly.

### F5 — medium: The speed bound is a component maximum, not |u|

- Evidence: `{"artifact_max_component_over_200_steps": 0.026764616754883425, "component_max_initial": 0.026500000000000024, "euclidean_200_step": "not_run; archived speed history stores only the component metric", "euclidean_max_initial": 0.028123587302044107, "euclidean_over_component_minus_one": 0.06126744536015405, "seed_23_equals_seed_24": true}`
- Affected scope: Stability metric wording and any reuse of the 0.2 bound.
- Reproduction: Evaluate the archived _max_speed on the initial field and independently compute max sqrt(ux^2+uy^2+uz^2).
- Remediation: Rename the metric max|u_i| or change the implementation to Euclidean |u| and regenerate evidence.

### F6 — medium: The artifact cannot independently reproduce momentum or per-level stability aggregates

- Evidence: `{"stored_command_or_runtime_identity": false, "stored_per_level_finite_positive_speed": false, "stored_per_step_ledger_residuals": false, "stored_source_hashes": false}`
- Affected scope: Evidence provenance and independent review.
- Reproduction: Inspect artifact and case keys; only aggregate momentum residual and aggregate finite/positive/min-population are present.
- Remediation: Store per-step ledger moments, per-level stability records, source hashes, command, and runtime identity in the next evidence version.

### F7 — low: The recorded seed does not affect the initial field

- Evidence: `{"artifact_max_component_over_200_steps": 0.026764616754883425, "component_max_initial": 0.026500000000000024, "euclidean_200_step": "not_run; archived speed history stores only the component metric", "euclidean_max_initial": 0.028123587302044107, "euclidean_over_component_minus_one": 0.06126744536015405, "seed_23_equals_seed_24": true}`
- Affected scope: Reproducibility wording.
- Reproduction: Call the archived _initial_field with seeds 23 and 24 and compare tensors; inspect AST for random draw calls.
- Remediation: State that the field is deterministic and seed-independent, or introduce an actual seeded perturbation.

### F8 — medium: The injected-mass test is tautological and long-horizon gates are untested

- Evidence: `{"covered_invariants": ["strict nesting and reflux configuration", "initial field finite/positive", "moment readout", "negative control", "one short L1 float64 run"], "injected_mass_test_recomputes_flags_manually": true, "missing_checks": ["float32 long-horizon gate", "multi-level long-horizon gate", "global momentum drift gate", "Euclidean speed norm", "seed semantics", "preregistration fidelity", "artifact provenance and semantic mutation rejection"], "short_real_run_is_L1_float64_20_steps": true, "test_count": 9, "test_names": ["test_configs_are_strictly_nested_and_reflux_on", "test_configs_reject_invalid_level_count", "test_initial_field_is_finite_positive_and_seeded", "test_moments_mass_matches_population_sum", "test_max_speed_of_equilibrium_is_bounded", "test_momentum_residual_captures_zero_mass_nonzero_momentum", "test_negative_control_flags_momentum_only_defect", "test_short_real_run_passes_all_gates", "test_gate_flags_injected_mass_drift"]}`
- Affected scope: X91 test suite.
- Reproduction: Inspect test_gate_flags_injected_mass_drift: it mutates the output dictionary and recomputes the same flags manually; the only real run is L1 float64 for 20 steps.
- Remediation: Factor the gate into a pure function, test it directly, and add float32/multi-level long-horizon and evidence-contract tests.

## Checks not run

- 200-root-step solver rerun.
- per-step reflux-ledger residual reproduction.
- per-level finite/positive/speed history reproduction.
- Euclidean speed over the 200-step horizon.
- SUBOFF C_T or experimental accuracy assessment.

## Disposition

**request changes before merging X91 long-horizon evidence**.

The stored mass summaries replay exactly, but the preregistration, monotonicity claim, momentum-gate semantics, speed wording, and evidence provenance require correction before merge. The stability conclusion may still hold, but the archived component metric is not the claimed Euclidean `|u|`.

Status: **待独立复核**.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x109_x91_long_horizon_audit.py --check
PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x109_test_x91_long_horizon_audit.py
```
