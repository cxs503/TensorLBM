# Adversarial review: collision-path AD/FD gate

Task key: `theme-adapp-1230-1453-37`  
Scenario: `infra-for:suboff`  
Serves: `pending-card` — AD gradient numerical trustworthiness for SUBOFF geometry/wall-parameter optimization.

## Independence limitations

This review and the remediation were performed by the same execution context. It is an adversarial self-review, not an independent model-family verification. Raw loss values were recomputed without using the harness `pass` fields for the legacy counterexample, but engineering acceptance remains pending an independent verification ticket.

## Scope and checks performed

- Read the harness contract, implementation, existing tests and archived v1 results.
- Reconstructed the legacy FP32 `tau` acceptance path from raw loss evaluations.
- Tested a 50% AD-gradient corruption on all five FP32 collision paths.
- Injected inert `tau` entries into the aggregate.
- Tested localized-error behavior of the global max-relative metric.
- Ran the repaired harness on 3x3x3 and 4x4x4 states.
- Ran 46 new regression/adversarial tests and 11 existing harness tests.
- Ran 15 semantic bundle mutations and 2 legal controls through the new validator.

## Severity-ranked findings

### F1 — High — FP32 `tau` gate accepted large relative errors

**Evidence:** the legacy `10*eps/h` mixed bound accepted a 50% corruption on 5/5 FP32 paths. Its maximum accepted relative error ranged from 0.541541 to 1.251000. Raw FP32 FD differed from FP64 Richardson by up to 1.049000 relative, while FP32 AD agreed with FP64 Richardson to 1.305e-04 relative.

**Reproduction:** `PYTHONPATH=src python3 tools/theme-adapp-1230-1453-37_audit.py --check`.

**Impact:** a materially wrong `tau` gradient could be reported as passing, allowing an incorrect optimization direction to enter a SUBOFF sensitivity chain.

**Remediation:** use FP64 centred FD with step halving/Richardson as the reference; retain FP32 FD only as a noise diagnostic; gate with a per-component/scalar scaled mixed criterion.

### F2 — High — inert `tau` entries bypassed the aggregate

**Evidence:** the legacy `run_all` treated `tau_gated=false` as a pass. A synthetic bundle with 10 inert entries returned `all_gated_pass=true`.

**Reproduction:** `test_aggregate_fails_closed_on_inert_tau` injects inert entries and asserts the repaired aggregate is false.

**Impact:** a silent AD graph disconnection could be hidden from the script-level result even if a separate test noticed it.

**Remediation:** every path is now gated; inert entries fail both the case and aggregate.

### F3 — Medium — global max-relative normalization could hide localized errors

**Evidence:** for reference `[1e6, 1, 1]`, a `1e-4` error in the second component has global max-relative error below `1e-9`, but the per-component scaled metric exceeds 1.

**Reproduction:** `test_scaled_metric_detects_localized_error`.

**Impact:** a single large gradient component could mask errors in smaller components.

**Remediation:** state gradients use `max(|AD-FD64| / (atol + rtol*|FD64|)) <= 1`.

### F4 — Medium — result bundles lacked fail-closed semantic validation

**Evidence:** the repaired validator rejects 15/15 declared mutations and accepts 2/2 legal controls.

**Remediation:** `validate_results` checks schema, case identity, finiteness, reference binding, gating, inert state, scaled errors and aggregate consistency.

## Checks not run

- Full multi-step SUBOFF rollout or `C_T` accuracy comparison.
- Accelerator execution.
- Collision operators outside the five declared paths.
- Independent model-family verification.

These are `not_run`, not passed.

## Overstated claims corrected

- The v1 `all_gated_pass` flag was not sufficient evidence of FP32 `tau` gradient correctness.
- FP32 AD/FD32 disagreement in this harness is dominated by FP32 FD noise; it is not evidence that AD32 itself is wrong.
- No claim is made that the collision-level result proves full SUBOFF engineering accuracy.

## Disposition

- **Legacy implementation:** request changes (F1-F3).
- **Remediated implementation:** approve with notes, pending independent verification. The notes are the unrun scopes above and the same-model review limitation.

## Key result summary

```json
{
  "canonical_cases": 10,
  "canonical_all_gated_pass": true,
  "legacy_accepts_50pct_count": 5,
  "strict_rejects_50pct_count": 5,
  "legacy_min_max_accept_relative_error": 0.5415405405405406,
  "legacy_max_max_accept_relative_error": 1.2510000762939502,
  "ad32_fd64_max_relative_error": 0.00013047446789944583,
  "fd32_fd64_max_relative_error": 1.0490001709485801,
  "mutations_total": 15,
  "mutations_rejected": 15,
  "legal_controls_total": 2,
  "legal_controls_accepted": 2
}
```
