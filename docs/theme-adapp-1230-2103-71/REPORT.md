# SUBOFF shape-optimisation evidence reconciliation

## 1. Scope

This read-only audit reconciles the legacy shape-optimisation report with the current archived evidence. It does not rerun the solver, change the historical report, or grant engineering acceptance.

## 2. Method

Every source is bound by SHA-256. The audit parses the legacy missing-reference list and completion table, maps each reference to current evidence, recomputes the L=120 objective and drag comparison from stored primitives, and preserves blocked or missing records as non-results. Numeric comparisons use relative tolerance `1e-12`; structural and status comparisons are exact.

## 3. Results

| quantity | value |
|---|---:|
| source files | 9 |
| legacy missing references | 6 |
| superseded / partial / blocked / missing | 3 / 1 / 1 / 1 |
| stale completion rows | 3 |
| checks passed | 34 / 34 |
| maximum relative difference | 0.0 |
| current audit windows | [20] |
| W=20 legacy/current gradient max abs diff | 0.0 |
| loop iterations / history rows | 8 / 9 |
| loop initial J / final J | 0.10296057909727097 / 0.09202888607978821 |
| final L=120 parts / all stable | 4 / True |
| baseline mean C_D | 0.30986770326711227 |
| optimized mean C_D | 0.3089135294106741 |
| delta C_D | 0.0009541738564381452 |
| relative improvement | 0.0030792943129527377 |
| repeat spread | 0.0 |
| L=240 status / completed baseline / optimized | blocked / 2 / 0 |
| flow-through means / drift | 1.7404348430699998 / 0.84606362918 / 0.5138780216054479 |

## 4. Findings

### F1 [high] Legacy completion status is stale for three current evidence items

Evidence: `{"final_part_count": 4, "loop_iterations": 8, "machine_time_records": 22, "stale_completion_rows": [{"current_evidence": "docs/evidence/ad_opt120/loop.json", "item": "Remote L = 120 optimisation loop", "legacy_level": "not done", "supported": true}, {"current_evidence": "docs/evidence/ad_opt120/eval_L120.json", "item": "Final evaluation (fast path from rest, repeats)", "legacy_level": "not done", "supported": true}, {"current_evidence": "docs/evidence/ad_opt120/jobs.json", "item": "Machine-time ledger (section 11)", "legacy_level": "not done", "supported": true}]}`

Impact: Readers can repeat completed work or distrust current evidence because the legacy entry point still says not done.

Remediation: Add a dated crosswalk to the current evidence and update the three legacy status rows without deleting the historical record.

### F2 [high] The W=4 gradient audit remains missing

Evidence: `{"current_audit_windows": [20], "legacy_reference": "audit_fp32_W4_raw.json"}`

Impact: The report cannot claim a measured W=4 versus W=20 window-sensitivity study.

Remediation: Keep W=4 explicitly unmeasured until a raw audit record with finite-difference primitives is archived.

### F3 [high] The L=240 shape comparison remains blocked

Evidence: `{"completed_baseline_repeats": 2, "completed_optimized_repeats": 0, "status": "blocked"}`

Impact: No L=240 direction, improvement, or accuracy claim is supported.

Remediation: Retain the blocked status and require both requested cases to complete before computing a comparison.

### F4 [medium] Six legacy missing references have no machine-readable crosswalk

Evidence: `{"mapping_counts": {"blocked": 1, "missing": 1, "partial": 1, "superseded": 3}, "mappings": [{"candidate": null, "candidate_sha256": null, "legacy": "audit_fp32_W4_raw.json", "reason": "the current audit contains W=20 only; no W=4 gradient record is present", "status": "missing"}, {"candidate": "docs/evidence/ad_opt120/audit.json", "candidate_sha256": "aa2f3628517515d103593e7caeba09905a7e86cb67baf5d3bc45749c7a6bb377", "legacy": "grad_audit_L120.json", "reason": "the current audit supplies W=20 but not the missing W=4 table", "status": "partial"}, {"candidate": "docs/evidence/ad_opt120/loop.json", "candidate_sha256": "611932acf7921e56881a6b8ac42bfc5ea96da9377f6cfca8cf9b7d2eec6a073d", "legacy": "loop_L120_raw.json", "reason": "the current evidence contains the corresponding completed record", "status": "superseded"}, {"candidate": "docs/evidence/ad_opt120/loop.json", "candidate_sha256": "611932acf7921e56881a6b8ac42bfc5ea96da9377f6cfca8cf9b7d2eec6a073d", "legacy": "loop_L120.json", "reason": "the current evidence contains the corresponding completed record", "status": "superseded"}, {"candidate": "docs/evidence/ad_opt120/eval_L120.json", "candidate_sha256": "a5ef94c0abe3bb9887fc4d0e5a0f0d95c14fe6d8c17d899ccbfa6875155f0e4f", "legacy": "final_L120.json", "reason": "the current evidence contains the corresponding completed record", "status": "superseded"}, {"candidate": "docs/evidence/ad_opt120/eval_L240.json", "candidate_sha256": "c29f78e81b53d20baac405fd84869cc3aa930e3f9811570a34f3b36808c14c24", "legacy": "audit_l240_raw.json", "reason": "the current L=240 record exists but explicitly remains blocked", "status": "blocked"}]}`

Impact: File existence alone cannot distinguish superseded, partial, blocked, and still-missing evidence.

Remediation: Use the mapping table in this audit as the reviewable crosswalk and bind it to source hashes.

### F5 [medium] The legacy force-settling claim is not reproduced by the archived history

Evidence: `{"flowthrough_drift_rel": 0.5138780216054479, "flowthrough_mean_1": 1.7404348430699998, "flowthrough_mean_2": 0.84606362918, "second_half_drift_rel": 0.02836887930745485}`

Impact: The claimed below-one-percent drift is not supported by the report's own two-flow-through definition.

Remediation: Replace the claim with the recomputed values or provide a different predeclared stationarity criterion and its raw evidence.

### F6 [medium] The legacy micro-loop reproduction command is stale

Evidence: `{"archived_iterations": 3, "archived_window": 2, "document_command": "--windows 4 --iters 2"}`

Impact: A reader following the command does not reproduce the archived micro-loop record.

Remediation: Align the command with window=2 and iters=3, or archive a new record for the documented command.

### F7 [info] Current L=120 repeats are deterministic, not an uncertainty estimate

Evidence: `{"baseline_mean_cd": 0.30986770326711227, "delta_cd": 0.0009541738564381452, "improvement_rel": 0.0030792943129527377, "optimized_mean_cd": 0.3089135294106741, "repeat_spread_rel": 0.0}`

Impact: Zero repeat spread must not be presented as statistical reproducibility or experimental validation.

Remediation: Label the repeats as bitwise deterministic and keep experimental error and independent verification separate.

## 5. Error judgment and limitations

- All 34 internal reconciliation checks pass: **yes**.
- The archived L=120 relative drag change is 0.0030792943129527377; it is **<3%**, but this is not an experimental-reference error and is not an engineering acceptance claim.
- The largest audited AD/FD relative error is not recomputed here because this task reconciles status and archived derived quantities; the separate numerical audit remains the source for that value.
- W=4 remains unmeasured and L=240 remains blocked; neither is counted as passed.
- No figure is included because this is a read-only evidence reconciliation, not a new field computation; the relevant curves remain in the archived force histories.
- Independent verification is pending. The executor does not self-approve engineering usability.

## 6. Disposition

**request_changes** — update the legacy entry point with the dated crosswalk, retain the W=4 and L=240 non-results, and keep the current L=120 result labelled as internal evidence pending independent review.
