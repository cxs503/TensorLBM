# X177 — adversarial audit of the X171 reference-repair evidence gate

## Scope and method

Target commit: `5ac82530a934be10f0bef79fb7ba4ce7056fb2ce`. The audit reconstructs the patched constructor call, executes the driver's real binding statements, and recomputes A1/A3/A5 from raw P1/P2/P3 and tau fields. It then applies 18 predeclared source/evidence mutations in temporary copies.

No solver step or remote job is used. The reference is the in-repo second-hand Table 14 transcription (grade C); the primary report remains withheld.

## Severity-ranked findings

- **HIGH — X171 isolated execution manually injects the very bindings it claims to verify.** 4/4 same-line-count binding renames leave X171 --check-evidence at PASS while the real patched call raises NameError.
- **HIGH — X171 --check accepts contract, raw-reference, result, identity, parser, and qualification mutations.** 12/12 primary and 2/2 supplemental predeclared evidence mutations are accepted by X171 --check.
- **MEDIUM — X171 independent reference path shares the production registry and is not source-independent.** X171 imports get_tow_tank_resistance_points, the same registry used by solver_run.py; X177 instead recomputes from raw P1/P2/P3 and tau fields.

## Controlled mutation results

- Source-binding mutations: X171 `--check-evidence` accepted **4/4**; X177 rejected **4/4**.
- Primary evidence mutations: X171 `--check` accepted **12/12**; X177 rejected **12/12**.
- Supplemental parser mutations: X171 `--check` accepted **2/2**; X177 rejected **2/2**.

| Mutation | Class | X171 check | X171 evidence | X177 reject | Expected issue |
|---|---|---:|---:|---:|---|
| rename_v_ms_binding | source_binding | True | True | True | True |
| rename_rt_n_binding | source_binding | True | True | True | True |
| rename_rho_binding | source_binding | True | True | True | True |
| rename_wsa_binding | source_binding | True | True | True | True |
| case_M1_threshold_5_to_15 | primary_evidence | True | True | True | True |
| case_decision_rule_2of3_to_1of3 | primary_evidence | True | True | True | True |
| case_hull_code_S0_to_AFF8 | primary_evidence | True | True | True | True |
| results_P1_RT_N_87.4_to_88.4 | primary_evidence | True | True | True | True |
| results_WSA_5.998_to_6.998 | primary_evidence | True | True | True | True |
| results_CT_ref_source_citation | primary_evidence | True | True | True | True |
| refs_nu_1.139e-6_to_1.0 | primary_evidence | True | True | True | True |
| artifact_Ct_cv_times_1.01 | primary_evidence | True | False | True | True |
| artifact_reference_error_pct_plus_1 | primary_evidence | True | False | True | True |
| artifact_run_id_changed | primary_evidence | True | False | True | True |
| case_duplicate_schema_key | primary_evidence | True | True | True | True |
| tau_anchor_grade_C_to_A | primary_evidence | True | True | True | True |
| artifact_duplicate_Ct_cv_key | supplemental_parser | True | True | True | True |
| x171_evidence_duplicate_lane_key | supplemental_parser | True | True | True | True |

## Independent reference recomputation

| Anchor | P1 C_T | P2 C_T | P3 C_T | tau C_T | X171 C_T | Max relative difference |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 0.0031420662705313055 | 0.0031420662705313055 | 0.0031420662705313055 | 0.0031420662705313055 | 0.0031420662705313055 | 0 |
| A3 | 0.0029919732879286941 | 0.0029919732879286941 | 0.0029919732879286941 | 0.0029919732879286941 | 0.0029919732879286941 | 0 |
| A5 | 0.0028392778547846219 | 0.0028392778547846219 | 0.0028392778547846219 | 0.002839277854784621 | 0.0028392778547846219 | 3.05e-16 |

Maximum relative difference: **3.05e-16**. This is agreement with a grade-C transcription, not primary-document verification.

## Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x177_x171_reference_audit.py --write
PYTHONPATH=src python3 tools/suboff_accuracy/x177_x171_reference_audit.py --check
PYTHONPATH=src pytest -q tools/suboff_accuracy/x177_test_x171_reference_audit.py
```

## Limitations and checks not run

- Same repository and same executor; no second model has reviewed this audit.
- No full solver run was performed; constructor execution is isolated after executing the real binding statements.
- The experimental reference remains a grade-C in-repo transcription because the primary report is withheld.
- Not run: full benchmark solver execution.
- Not run: remote or accelerated computation.
- Not run: primary-document acquisition or re-reading.
- Not run: independent human review.

## Disposition

**request changes to X171 evidence gate; retain the one-line repair but require real dataflow binding and strict evidence validation**. Status: pending independent review.
