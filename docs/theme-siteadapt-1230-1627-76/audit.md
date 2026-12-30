# T14 strict JSON evidence audit

- Baseline ref: `ea45115d9`
- Current commit: `f923264cb935`
- Baseline duplicate/non-finite accepted: 9/9
- Baseline malformed crashed: 4/4
- Current ambiguous/malformed rejected: 13/13
- Canonical controls accepted: 4/4
- Audit ok: `True`

| case | category | baseline | current | expected current |
|---|---|---|---|---|
| metrics_duplicate_job | duplicate | accepted | rejected | rejected |
| metrics_duplicate_nested_cores | duplicate | accepted | rejected | rejected |
| receipt_duplicate_schema | duplicate | accepted | rejected | rejected |
| receipt_duplicate_argv | duplicate | accepted | rejected | rejected |
| ledger_duplicate_requested_cores | duplicate | accepted | rejected | rejected |
| ledger_duplicate_wall_s | duplicate | accepted | rejected | rejected |
| metrics_nan_extra | nonfinite | accepted | rejected | rejected |
| receipt_infinity_extra | nonfinite | accepted | rejected | rejected |
| ledger_negative_infinity_extra | nonfinite | accepted | rejected | rejected |
| metrics_truncated | malformed | crash | rejected | rejected |
| receipt_truncated | malformed | crash | rejected | rejected |
| ledger_truncated | malformed | crash | rejected | rejected |
| metrics_invalid_utf8 | malformed | crash | rejected | rejected |
| canonical_metrics | canonical | accepted | accepted | accepted |
| canonical_receipt | canonical | accepted | accepted | accepted |
| canonical_ledger | canonical | accepted | accepted | accepted |
| canonical_mutation_audit | canonical | accepted | accepted | accepted |

Baseline modules are executed from the exact Git ref; current modules are executed from the working tree. A crash is never counted as a pass. Canonical controls are the archived metrics, archived receipt, a canonical ledger record, and the existing mutation audit.

Independence limitation: this is an executor-side adversarial audit, not an independent-model engineering acceptance. No remote compute was used.

Disposition: pending independent review.
