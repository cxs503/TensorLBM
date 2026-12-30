# X184 — independent adversarial audit of the X114 evidence gate

## 1. Case and frozen criteria

Target revision: `9cc31341f678`. Target evidence SHA-256: `5fb9aac8d0b89cd068d647d9009da35b2835057cacad8bbc61c01b82d7581a8f`. The audit asks whether X114 binds physical configuration, summary tail force, and raw force history strongly enough to reject coherent semantic mutations. No solver run is performed.

## 2. Method

The committed evidence is loaded with duplicate-key and non-finite-number rejection. Source hashes are checked against the target revision. Six coefficient arms, geometry, stationarity, and summary values are independently recomputed. Sixteen predeclared mutations are applied; coherent mutations refresh every derived field before probing the old gate. A strict gate additionally binds the canonical raw payload digest and exact physical configuration.

## 3. Results

X114 falsely accepted **12/16** mutations. The strict gate rejected **16/16** and accepted **4/4** legal controls. Maximum independent recomputation error: **1.482e-16**. Verdict: **X114_GATE_FAIL_OPEN_CONFIRMED**.

| mutation | X114 accepted | strict rejected | raw digest changed | first strict error |
|---|---:|---:|---:|---|
| tau_plus_10pct | yes | yes | yes | L40_Re1e3.config.tau: mismatch |
| r_over_l_rebound | yes | yes | yes | L40_Re1e3.config.r_over_l: mismatch |
| summary_tail_rebound | yes | yes | yes | L40_Re1e3.solver.fx_mean_tail: not bound to raw tail |
| raw_fx_history_rebound | yes | yes | yes | L40_Re1e3.solver.fx_mean_tail: not bound to raw tail |
| transverse_force_changed | yes | yes | yes | raw_payload: canonical digest mismatch |
| generated_at_rebound | yes | yes | yes | raw_payload: canonical digest mismatch |
| timing_zeroed | yes | yes | yes | L40_Re1e3.solver.wall_s: must be positive |
| scope_independence_overclaim | yes | yes | yes | scope: exact contract mismatch |
| limitation_removed | yes | yes | yes | limitations: exact contract mismatch |
| note_overclaim | yes | yes | yes | L40_Re1e3.note: unexpected claim text |
| summary_validated_flag | yes | yes | yes | summary: key set mismatch |
| config_extra_wall_model | yes | yes | yes | L40_Re1e3.config: key set mismatch |
| force_step_reordered | no | yes | yes | L40_Re1e3.force_history[1].step: mismatch |
| source_hash_zeroed | no | yes | yes | sources: target snapshot hash mismatch |
| stationary_set_true | no | yes | yes | L40_Re1e3.stationarity: strict replay mismatch |
| mutation_result_flipped | no | yes | yes | mutation_campaign: unresolved mutation |

### Severity-ranked findings

- **HIGH X184-F1 — Physical configuration is not fully bound**: tau_plus_10pct is accepted by X114; r_over_l_rebound is accepted after derived normalization is refreshed.
- **HIGH X184-F2 — Summary tail force is not bound to the raw tail**: summary_tail_rebound is accepted after summary error and normalization are refreshed; X114 records but does not gate the discrepancy.
- **HIGH X184-F3 — Raw force history has no immutable artifact binding**: raw_fx_history_rebound is accepted after all derived fields are refreshed; transverse force changes are also accepted.
- **MEDIUM X184-F4 — Timing, limitation, note, and overclaim fields are unchecked**: Six predeclared metadata/claim mutations are accepted by X114.
- **MEDIUM X184-F5 — Canonical evidence is stale against current source**: Current production source hash differs from the target snapshot; the unmodified X114 --check returns rc=1 on current main.

## 4. Interpretation and limitations

The target's original 25 single-defect mutations are necessary but insufficient: coherent multi-field rebinding preserves internal consistency while changing physical meaning. X114 also records a summary-tail discrepancy without gating it. The strict gate rejects these cases by binding the exact raw payload and configuration identities. The canonical X114 evidence is historical: its production-source hash matches the target revision but not current main.

## 5. Error judgment

Independent recomputation maximum error is 1.482e-16, below the predeclared 1e-12 threshold. Physical C_T error against the experimental anchor is **not evaluated** because no solver was run and all six target runs are not stationary. The answer to whether C_T is within 3% is therefore **not evaluated**, not passed.

## 6. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x184_x114_evidence_audit.py --run
PYTHONPATH=. python3 tools/suboff_accuracy/x184_x114_evidence_audit.py --check
PYTHONPATH=. pytest -q tools/suboff_accuracy/x184_test_x114_evidence_audit.py
```

Status: pending independent review. This audit does not replace engineering acceptance.
