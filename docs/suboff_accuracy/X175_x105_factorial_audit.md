# X175 — independent adversarial audit of X105 factorial evidence

## Result

- Independent reconstruction: **50/50** runs; **50/50** remain nonstationary.
- Controls: **18/18** bitwise identical; main effects **24**, interactions **36**.
- Maximum absolute differences: area **0.000e+00**, C_T windows **0.000e+00**, stationarity **0.000e+00**, effects **0.000e+00**, OAT rows **0.000e+00**.
- X105 false accepts: **18/18**; X175 strict rejections: **18/18**.
- Maximum interaction ratio: **0.0193530953107**; all six gates pass: **True**.
- Campaign metadata observation: **32/32** factorial `order_index` values conflict with the current enumerator; `run_order` itself reproduces exactly.

- Disposition: **request changes** to X105 before production use as an evidence gate. Status: pending independent review.

## Scope and method

The audit reads the committed X105 JSON, Markdown and X56 archive. For each of the 50 runs it independently derives the coded configuration, wetted area, dense force steps, C_T series, three window means, frozen stationarity triple and ledger row. It then rebuilds the 18 control comparisons, six factorial effect groups, 24 OAT comparisons and final verdict without calling X105's derived-result functions.

Eighteen predeclared mutations probe raw force, derived C_T, physical metadata, stationarity, ledger, JSON typing/keys, Markdown and timestamps. The original X105 validator and the strict reference gate are run on the same mutations.

## Reconstruction

| Quantity | Independently rebuilt | X105 archived | Maximum absolute difference |
|---|---:|---:|---:|
| Runs | 50 | 50 | 0.000e+00 (area) |
| Controls | 18 | 18 | 0.000e+00 (force) |
| Main effects | 24 | 24 | 0.000e+00 |
| Interactions | 36 | 36 | 0.000e+00 |
| OAT rows | 24 | 24 | 0.000e+00 |

All C_T values remain diagnostic only: every run has zero warm-up and less than one flow-through, so no physical resistance or experimental-accuracy claim is made.

## Mutation matrix

| ID | Class | X105 accepted | X175 accepted | Expected X105 |
|---|---|---:|---:|---:|
| M01 | factorial_raw_force_value | True | False | True |
| M02 | factorial_force_step_index | True | False | True |
| M03 | coherent_derived_ct_and_effects | True | False | True |
| M04 | wetted_area_metadata | True | False | True |
| M05 | inflow_metadata | True | False | True |
| M06 | reynolds_metadata | True | False | True |
| M07 | soft_band_metadata | True | False | True |
| M08 | geometry_multiplier_metadata | True | False | True |
| M09 | coded_factor_metadata | True | False | True |
| M10 | stationarity_metrics | True | False | True |
| M11 | nonnull_ledger_ct | True | False | True |
| M12 | ledger_reynolds_and_flow_through | True | False | True |
| M13 | normalization_declaration | True | False | True |
| M14 | archive_path_binding | True | False | True |
| M15 | boolean_integer_type_confusion | True | False | True |
| M16 | duplicate_json_key | True | False | True |
| M17 | markdown_tamper | True | False | True |
| M18 | invalid_utc_run_date | True | False | True |

## Severity-ranked findings

### X175-F1 — Factorial raw force histories are not bound to derived C_T or effects

Severity: **high_blocking**.

Evidence: M01, M02, M03.

Remediation: Recompute dense force steps, C_T, window means and factorial effects from raw history and configuration; reject any mismatch.

### X175-F2 — Physical configuration, wetted area and normalization metadata are trusted

Severity: **high_blocking**.

Evidence: M04, M05, M06, M07, M08, M09, M13, M14.

Remediation: Derive all run metadata from the coded design and bind archive path, schema and hash.

### X175-F3 — Stationarity metrics and ledger semantics are not validated

Severity: **high_blocking**.

Evidence: M10, M11, M12.

Remediation: Independently recompute the frozen stationarity triple and validate every ledger field, including null C_T for nonstationary runs.

### X175-F4 — JSON type and duplicate-key semantics are fail-open

Severity: **medium**.

Evidence: M15, M16.

Remediation: Use typed recursive comparison and reject duplicate keys and non-standard constants during parsing.

### X175-F5 — Markdown and run-date evidence are outside the validation boundary

Severity: **medium**.

Evidence: M17, M18.

Remediation: Bind the Markdown artifact by hash and require valid UTC run timestamps.

### X175-F6 — Archived factorial order_index values conflict with the current campaign enumerator

Severity: **medium**.

Evidence: observed_mismatches=32.

Remediation: Regenerate order_index from the deterministic campaign or explicitly version the chunked-run convention; keep run_order as the authoritative execution order.

## Interpretation and limits

The archived numerical conclusion is reproduced: all 50 runs are nonstationary, 18/18 controls reproduce, and the six interaction gates pass. The defects are latent for this transient snapshot but block production use of the X105 gate as an evidence boundary.

The audit does not establish that archived forces were fabricated. It establishes that the current validator cannot distinguish the original bundle from the tested semantic mutations.

## Checks not run

- Solver execution and remote compute.
- Experimental-anchor comparison and grid convergence.
- Future stationary candidate promotion and full repository regression.

## Independence limitations

- Same executor and working-tree context; no second-model or human review.
- No solver step, remote job, grid-convergence study or experimental comparison was performed.
- The strict gate reuses production geometry and archive inputs but not X105 derived C_T, effect, control or stationarity functions.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x175_x105_factorial_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x175_test_x105_factorial_audit.py
```

No solver step, remote job or GPU job is used. Engineering acceptance remains subject to independent review.
