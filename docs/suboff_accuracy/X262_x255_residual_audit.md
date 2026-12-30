# X262 — residual audit of the X255 archive-evidence contract

**Status: implementation complete, pending independent review.**

## 1. Scope

This audit challenges the X255 archive loader and bundle validator with ambiguous JSON, non-finite constants, conflicting step aliases, symlink sources, and mixed-type summary keys. No solver step or physical resistance calculation is performed.

## 2. Method

Eleven predeclared single-concept mutations are applied to one canonical AFF-1 archive or its review bundle. X255 and the strict X262 gate are invoked independently. Eight legal controls cover canonical data, JSON round-trips, key reordering, benign metadata, and bundle ordering.

## 3. Results

| Case | X255 | X262 strict |
|---|---:|---:|
| duplicate_meta_run_id | accept | reject |
| duplicate_history_step | accept | reject |
| duplicate_history_ct_cv | accept | reject |
| duplicate_config_lattice_speed | accept | reject |
| total_steps_alias_conflict | accept | reject |
| nonfinite_extra_meta_nan | accept | reject |
| nonfinite_extra_config_inf | accept | reject |
| symlink_source | accept | reject |
| summary_extra_int_key | TypeError | reject |
| summary_extra_tuple_key | TypeError | reject |
| summary_extra_none_key | TypeError | reject |

X255 false accepts: 8/11; crashes: 3/11.
X262 strict rejections: 11/11; crashes: 0/11.
Legal controls accepted by X262: 8/8.

## 4. Interpretation

The predeclared prediction was confirmed: X255 accepts eight ambiguous archive cases and crashes on three mixed-key summary cases. The strict gate rejects all eleven without crashing and accepts all eight legal controls. These are evidence-contract defects, not physical C_T accuracy results.

## 5. Limitations

- No solver step, remote job, grid study, or experimental comparison was run.
- The audit does not change X255 or claim that the four archives became stationary.
- Independent different-model review remains not run.
- Results do not replace professional review or approval for ship safety.

## 6. Reproduction

```bash
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x262_x255_residual_audit.py
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x262_x255_residual_audit.py --check
PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x262_test_x255_residual_audit.py
```
