# X241 — non-identity resume override binding audit

## 1. Case and contract

The target is the public resume-input wrapper in X236.  A resume artifact carries force-history samples plus metadata that determines chunk provenance, warmup, resume point, and sample count.  X236 binds identity fields in `current_meta` and `current_config`, but X231 writes each override object wholesale into the merged artifact.  The audit asks whether non-identity override fields can therefore be changed without changing the run identity.

- Target commit: `8b5fd1bc53990d8ff82f6d69b3e32d4d09e28a84`

- Target source blob: `dc0a825e74c1ce1b70e22a9d302c17437bfe9d48`

- Bound target files: `docs/suboff_accuracy/X231_resume_merge_audit.json`, `docs/suboff_accuracy/X236_resume_input_audit.json`, `docs/suboff_accuracy/X236_resume_input_audit.md`, `tools/suboff_accuracy/x231_resume_merge_guard.py`, `tools/suboff_accuracy/x236_test_x231_resume_input_audit.py`, `tools/suboff_accuracy/x236_x231_resume_input_audit.py`

The predeclared decision rule was: X236 falsely accepts all 12 non-identity override mutations; X241 rejects all 12 with zero crashes and accepts all six legal controls.  The mutation and control sets were frozen before execution.

## 2. Method

1. Load the archived four-sample same-identity resume input from X236.
2. Keep the embedded current artifact canonical and mutate only `current_meta` or `current_config`.
3. Run X236 and X241 on each predeclared case.
4. Project the merged metadata/config fields and compare them with a canonical safe merge.
5. Recompute the complete evidence JSON in `--check` and compare every field with type-sensitive equality.

No solver step, remote job, accelerator job, or node-hour was used.  The production driver, X231, and X236 were not modified.

## 3. Results

Summary copied programmatically from `X241_override_binding_audit.json`:

```json
{
  "gpu_jobs": 0,
  "legal_control_total": 6,
  "mutation_total": 12,
  "node_hours": 0.0,
  "remote_jobs": 0,
  "solver_steps": 0,
  "x236_crashes": 0,
  "x236_false_accepts": 12,
  "x236_legal_control_accepts": 6,
  "x236_persisted_output_mutations": 9,
  "x241_crashes": 0,
  "x241_legal_control_accepts": 6,
  "x241_mutation_rejections": 12
}
```

### Predeclared invalid overrides

| Case | X236 accepted | Persisted in merged output | X241 accepted | X241 rejection reason |
|---|---:|---:|---:|---|
| `meta_chunks_cleared` | true | true | false | current_meta.chunks override conflicts with embedded artifact |
| `meta_chunks_count_tampered` | true | true | false | current_meta.chunks override conflicts with embedded artifact |
| `meta_steps_shifted` | true | false | false | current_meta.steps override conflicts with embedded artifact |
| `meta_n_series_samples_shifted` | true | false | false | current_meta.n_series_samples override conflicts with embedded artifact |
| `config_warmup_steps_shifted` | true | true | false | current_config.warmup_steps override conflicts with embedded artifact |
| `config_warmup_steps_bool` | true | true | false | current_config.warmup_steps override conflicts with embedded artifact |
| `config_resumed_from_step_shifted` | true | true | false | current_config.resumed_from_step override conflicts with embedded artifact |
| `config_resumed_from_step_null` | true | true | false | current_config.resumed_from_step override conflicts with embedded artifact |
| `config_steps_shifted` | true | false | false | current_config.steps override conflicts with embedded artifact |
| `meta_extra_approval` | true | true | false | current_meta keys differ from embedded artifact: missing=[], extra=['engineering_acceptance'] |
| `config_extra_verification` | true | true | false | current_config keys differ from embedded artifact: missing=[], extra=['verification'] |
| `meta_extra_stationarity_claim` | true | true | false | current_meta keys differ from embedded artifact: missing=[], extra=['stationarity'] |

Nine mutations persist into the merged artifact: two chunk metadata changes, two warmup changes, two resume-point changes, and three extra declaration fields.  Three mutations of `steps` or `n_series_samples` are accepted by X236 but normalized by X231 summary recomputation; they remain input-contract false accepts, not persisted output contamination.

### Legal controls

| Control | X236 accepted | X241 accepted | Samples | Steps |
|---|---:|---:|---:|---|
| `canonical_safe_merge` | true | true | 4 | [1, 2, 3, 4] |
| `json_roundtrip` | true | true | 4 | [1, 2, 3, 4] |
| `reordered_keys` | true | true | 4 | [1, 2, 3, 4] |
| `runner_carried_prefix` | true | true | 4 | [1, 2, 3, 4] |
| `one_then_three_chunks` | true | true | 4 | [1, 2, 3, 4] |
| `benign_audit_note` | true | true | 4 | [1, 2, 3, 4] |

## 4. Figure

No flow-field figure is produced because this is a static data-contract audit with zero solver steps.  The mutation table and machine-readable JSON are the complete evidence for the claimed defect counts.

## 5. Notes and limits

- X235 audits merged-output field binding and X236 audits public-input identity binding.  X241 is complementary: it binds the entire override object before a fresh safe merge can inherit malicious non-identity values.
- The six legal controls cover canonical data, JSON round-trip, key reordering, runner-carried prefix, 1+3 chunking, and benign extra metadata embedded in the current artifact.
- Consistent full overrides are also accepted by dedicated tests; the strict gate rejects only overrides that differ from the embedded artifact.
- Same executor performed implementation and tests.  Different-model independent review is not run and remains pending.
- No physical C_T, grid convergence, stationarity, or engineering-acceptance claim is made.

## 6. Error judgment and disposition

The result is a contract-defect count, not a physical error percentage.  X236 falsely accepted **12/12** predeclared non-identity overrides; X241 rejected **12/12**, accepted **6/6** legal controls, and crashed **0** times.  Nine accepted mutations persisted into merged output.

Whether SUBOFF C_T is below 3% relative to experiment is **not evaluated** because no physical computation was performed and no experimental reference comparison is in scope.

Disposition: **request changes to X236 before its public override API is reused as an SP1 evidence authority**.  The X241 companion gate is implementation complete, pending independent verification.

## 7. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x241_x236_override_binding_audit.py --build docs/suboff_accuracy/X241_override_binding_audit.json
PYTHONPATH=. python3 tools/suboff_accuracy/x241_x236_override_binding_audit.py --check docs/suboff_accuracy/X241_override_binding_audit.json
PYTHONPATH=. python3 -O tools/suboff_accuracy/x241_x236_override_binding_audit.py --check docs/suboff_accuracy/X241_override_binding_audit.json
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x241_test_x236_override_binding_audit.py
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x236_test_x231_resume_input_audit.py tools/suboff_accuracy/x241_test_x236_override_binding_audit.py
```
