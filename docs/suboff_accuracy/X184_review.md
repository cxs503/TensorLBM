# X184 review — independent adversarial audit of the X114 evidence gate

## Scope and independence

- Target revision: `9cc31341f678`.
- Target tool SHA-256: `9d9b85efd1cdae92d591513eb0133a6377021e5d10efcb94d2edf0109002e1d7`.
- Target evidence SHA-256: `5fb9aac8d0b89cd068d647d9009da35b2835057cacad8bbc61c01b82d7581a8f`.
- This is a static reimplementation and mutation audit. No solver was rerun, no remote job was submitted, and no physical accuracy claim is made.
- The target production source changed after the target revision. The audit binds the historical snapshot and does not claim current-source equivalence.

## Severity-ranked findings

1. **HIGH X184-F1 — physical configuration is not fully bound.** `tau_plus_10pct` is accepted unchanged by X114. `r_over_l_rebound` is accepted after all derived normalization fields are refreshed. The strict gate rejects both by checking the exact physical configuration and canonical raw digest.
2. **HIGH X184-F2 — summary tail force is not bound to the raw tail.** `summary_tail_rebound` is accepted after the reported discrepancy and normalization are refreshed. X114 records `summary_tail_scaled_error` but does not gate it. The strict gate requires `fx_mean_tail` to agree with the independently computed raw-file tail and rejects the mutation.
3. **HIGH X184-F3 — raw force history has no immutable artifact binding.** `raw_fx_history_rebound` is accepted after the full force history and every derived field are refreshed. Finite changes to transverse force are also accepted. The strict gate binds the canonical raw payload SHA-256 `ca5cdd9494b0455068ae27ea4d9da6d07d063736bd55e87e2246bb1284326207` and the evidence-file SHA-256 `5fb9aac8d0b89cd068d647d9009da35b2835057cacad8bbc61c01b82d7581a8f`, and rejects both.
4. **MEDIUM X184-F4 — metadata and claim fields are unchecked.** X114 accepts zeroed timing, an independence overclaim, a removed limitation, a validated-C_T note, an extra validated summary flag, and an extra wall-model configuration key. The strict gate rejects all six.
5. **MEDIUM X184-F5 — canonical evidence is stale against current source.** The production source hash differs from the target snapshot. The unmodified X114 `--check` returns rc=1 on current main, and its existing suite reports `2 failed, 43 passed`; both failures are the production-source hash binding. This is fail-closed behavior, but it means the historical artifact is not a current-main replay.

## Reproduction and checks performed

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x184_x114_evidence_audit.py --run
PYTHONPATH=. python3 tools/suboff_accuracy/x184_x114_evidence_audit.py --check
PYTHONPATH=. pytest -q tools/suboff_accuracy/x184_test_x114_evidence_audit.py
```

- X184 pytest: **41 passed, 0 failed, 0 skipped**, one third-party deprecation warning.
- X184 `--check`: rc=0; fresh replay matches stored mutation and legal-control results.
- Independent recomputation: **6/6** coefficient arms and stationarity records exact; maximum scaled/relative error **1.482e-16**.
- Mutation campaign: X114 falsely accepted **12/16**; strict gate rejected **16/16**.
- Legal controls: strict gate accepted **4/4**.

## Overstated claims and checks not run

- X114's original “25/25 mutations rejected” statement is correct only for its original single-defect set; it is not a completeness claim against coherent multi-field rebinding.
- No solver run, grid/time convergence, remote production run, or comparison to the experimental anchor was performed.
- Physical C_T error against the main anchor and the question “within 3%?” are **not evaluated**, not passed.
- Independent review by a different model family has not been performed.

## Error judgment and disposition

Independent evidence recomputation error is **1.482e-16**, below the predeclared `1e-12` threshold. Physical error is not evaluated. **Request changes before X114 is used as a general C_T evidence generator.** X184 is pending independent review and does not replace engineering acceptance.
