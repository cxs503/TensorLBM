# X174 — supplemental raw-artifact audit of X170

## 1. Case and reference qualification

The target is the archived X170 fixed-Re Mach micro-diagnostic bundle: twelve arms at L=20/30, three lattice speeds, and one repeat per arm. The audit does not use an experimental drag reference and makes no `<3%` accuracy statement. All target arms remain non-stationary micro diagnostics.

## 2. Method

Twelve mutation classes were preregistered before execution. Each mutation changes one raw-artifact field or the JSON key structure, refreshes the artifact hash where applicable, and invokes the unchanged X170 `--check`. X174 then applies strict JSON loading and independently recomputes result means, the control-volume momentum identity, the runner stationarity report, and wall-stress applicability.

## 3. Results

- X170 false accepts: **12/12**.
- X174 strict rejections: **12/12**; original accepted: **True**.
- Maximum result-mean absolute delta: `2.220e-16`.
- Maximum momentum-identity absolute delta: `2.220e-16`.
- Maximum observer-difference delta: `5.684e-14` percentage points.
- Stationarity reports reproduced: `12/12`; wall diagnostics reproduced: `12/12`.

| mutation | X170 rc | X170 accepted | X174 accepted | X174 rejection |
|---|---:|---|---|---|
| raw_drag_stationarity_rebind | 0 | True | False | x170_L20_u0.03: raw drag stationarity report is not reproducible |
| raw_wall_stress_applicability_rebind | 0 | True | False | x170_L20_u0.03: wall-stress applicability y_plus_mean is not reproducible |
| raw_positivity_limiter_rebind | 0 | True | False | x170_L20_u0.03: positivity-limiter diagnostic is not bound to the frozen artifact |
| raw_reference_fields_rebind | 0 | True | False | x170_L20_u0.03: raw reference fields are not bound to the zero-reference micro run |
| raw_y_plus_history_rebind | 0 | True | False | x170_L20_u0.03: inconsistent y-plus min/mean/max ordering |
| wall_traction_source_scheme_rebind | 0 | True | False | x170_L20_u0.03: wall traction source scheme drift |
| raw_cv_import_channel_rebind | 0 | True | False | x170_L20_u0.03: control-volume momentum identity failed at step 1 |
| raw_cv_change_channel_rebind | 0 | True | False | x170_L20_u0.03: control-volume momentum identity failed at step 1 |
| raw_force_step_sequence_rebind | 0 | True | False | x170_L20_u0.03: raw force step sequence drift at index 1 |
| raw_configuration_extra_key_injection | 0 | True | False | x170_L20_u0.03: raw configuration key set drift |
| raw_artifact_extra_key_injection | 0 | True | False | x170_L20_u0.03: raw artifact key set drift |
| duplicate_json_key_injection | 0 | True | False | duplicate JSON key: schema |

## 4. Figure

No field cloud is produced because the audit retains and mutates evidence records only; no population field is generated. The published progress report uses a mutation-outcome bar chart instead.

## 5. Limitations and failure modes

- Same repository and embedded artifacts; no independent solver or new physical run.
- Exploratory code inspection preceded formal preregistration; no blind solver prediction is claimed.
- The strict gate is specific to the frozen X170 artifact schema and must be versioned when that schema changes.
- All X170 arms remain non-stationary micro diagnostics; this audit does not promote them to main-anchor evidence.

## 6. Error judgment and disposition

There is no qualified experimental baseline for this evidence-gate audit, so the `<3%` question is not applicable. The relevant errors are internal: all independent raw-data recomputations are at or below `1e-12`, while X170 falsely accepts all twelve preregistered mutations. Disposition: **REQUEST_CHANGES_TO_EVIDENCE_GATE**. Status: **待独立复核**.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x174_x170_raw_result_audit.py --check
PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x174_test_x170_raw_result_audit.py
```
