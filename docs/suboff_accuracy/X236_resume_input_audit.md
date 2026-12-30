# X236 — residual audit of the X231 public resume-input contract

## 1. Case and contract

X231 introduced a merge gate for SUBOFF force-history continuation. Its public `merge_resume_artifacts` accepts optional `current_meta` and `current_config` overrides, checks run identity, contiguous steps, and recomputes force summaries. The archived X231 evidence contains a real four-sample same-identity continuation (`steps=[1,2,3,4]`) produced by a micro-scale production-path reproduction. X236 asks whether the **public input contract** fails closed when overrides contradict the current artifact, required scheme fields are absent, or either artifact is diverged/non-finite.

This is a static evidence-integrity audit. It does not run a solver and makes no physical resistance-accuracy claim.

## 2. Method

- Bound target commit: `b827dec925cc23a922a25af88eb24608c01a4a82`; target blob: `0846863799db10796fa79ad63863c92f9744e0c4`.
- Verified SHA-256 for the X231 implementation, tests, machine evidence, and report before every evaluation.
- Reconstructed the X231 call path independently and generated 12 predeclared single-concept invalid inputs from the archived four-sample continuation.
- Ran X231 and the X236 wrapper on identical inputs. X236 rejects override/embedded-identity conflicts, missing current scheme fields, previous/current divergence or non-finite flags, and non-positive/non-real/boolean reference areas before delegating to X231.
- Ran six legal controls: canonical merge, JSON roundtrip, key reordering, runner-carried prefix, 1+3 chunking, and benign extra metadata.
- Compared raw outcomes, not author summaries. The machine evidence is recomputed by `--check` and bound to the target input bytes.

## 3. Results

Summary copied from `X236_resume_input_audit.json`:

```json
{
  "gpu_jobs": 0,
  "legal_control_total": 6,
  "mutation_total": 12,
  "node_hours": 0.0,
  "remote_jobs": 0,
  "solver_steps": 0,
  "x231_false_accepts": 12,
  "x231_legal_control_accepts": 6,
  "x236_legal_control_accepts": 6,
  "x236_mutation_rejections": 12
}
```

### Predeclared invalid inputs

| Case | X231 accepted | X236 accepted | X236 rejection reason |
|---|---:|---:|---|
| embedded_run_id_conflicts_with_meta_override | true | false | current_meta.run_id override conflicts with embedded artifact |
| embedded_anchor_conflicts_with_meta_override | true | false | current_meta.anchor override conflicts with embedded artifact |
| embedded_grid_conflicts_with_meta_override | true | false | current_meta.grid override conflicts with embedded artifact |
| embedded_reference_source_conflicts_with_meta_override | true | false | current_meta.ct_reference_source override conflicts with embedded artifact |
| embedded_shape_conflicts_with_config_override | true | false | current_config.shape_zyx override conflicts with embedded artifact |
| embedded_lattice_speed_conflicts_with_config_override | true | false | current_config.lattice_speed override conflicts with embedded artifact |
| current_schema_missing | true | false | current schema is missing |
| current_wall_scheme_missing | true | false | current wall_traction_source_scheme is missing |
| previous_diverged_at_step_nonnull | true | false | previous result.diverged_at_step must be null |
| previous_finite_false | true | false | previous result.finite must be true |
| current_finite_false | true | false | current result.finite must be true |
| previous_and_current_reference_area_bool | true | false | previous result.reference_area must be a real number, not bool |

### Legal controls

| Control | X231 accepted | X236 accepted | Samples |
|---|---:|---:|---:|
| canonical_safe_merge | true | true | 4 |
| json_roundtrip | true | true | 4 |
| reordered_keys | true | true | 4 |
| runner_carried_prefix | true | true | 4 |
| one_then_three_chunks | true | true | 4 |
| benign_audit_note | true | true | 4 |

The six override cases are material because X231 writes the previous identity into the merged artifact while the current artifact embedded a different run id, anchor, grid, reference source, shape, or lattice speed. The two missing-scheme cases produce merged artifacts without the corresponding scheme field. The three state cases hide prior divergence/non-finite status behind a recomputed finite summary. The reference-area case preserves a boolean as if it were a physical area.

## 4. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x236_x231_resume_input_audit.py --build docs/suboff_accuracy/X236_resume_input_audit.json
PYTHONPATH=. python3 tools/suboff_accuracy/x236_x231_resume_input_audit.py --check docs/suboff_accuracy/X236_resume_input_audit.json
PYTHONPATH=. python3 -O tools/suboff_accuracy/x236_x231_resume_input_audit.py --check docs/suboff_accuracy/X236_resume_input_audit.json
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x236_test_x231_resume_input_audit.py
```

## 5. Notes and limits

- No solver step, remote job, accelerator job, or node-hour was used.
- Four samples are sufficient to test data-structure contracts but not physical stationarity.
- X235 audits X231's merged-output field binding; X236 is deliberately limited to the public merge-input contract. The two lanes are complementary.
- The target module and production driver are unchanged. Integration of the X236 wrapper remains a reviewable proposal.
- Same executor performed implementation and tests. Independent different-model review is **not run / pending**.

## 6. Error judgment and disposition

The result is a contract-defect count, not a physical error percentage. X231 false accepted **12/12** predeclared invalid public inputs; X236 rejected **12/12** and accepted **6/6** legal controls. The question whether SUBOFF C_T is below 3% is **not evaluated** because no physical computation was performed.

Disposition: **request changes to X231 before its public merge API is reused as an SP1 evidence authority**. The X236 companion gate is implementation complete, pending independent verification.

## 7. Verification snapshot

`X236_verification.json` records the final replay: targeted pytest **63 passed**, combined X231+X236 pytest **105 passed**, normal and optimized `--check` rc=0, `py_compile` rc=0, and strict site scans empty for every added repository file. These are implementation checks only; independent review remains pending.
