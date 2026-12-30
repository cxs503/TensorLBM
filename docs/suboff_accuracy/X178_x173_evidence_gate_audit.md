# X178 — adversarial audit of the X173 evidence-file contract

**Disposition: REQUEST_CHANGES_TO_X173_EVIDENCE_PARSER.** Status: **待独立复核**.

## Scope and reference qualification

This audit keeps the X170 raw artifacts, X173 Markdown, X173 preregistration, and both tool files fixed by SHA-256. It mutates only the X173 evidence JSON text, numeric types, and `created_at` field. No experimental reference is used and no physical accuracy claim is made.

## Method

The legacy path calls `x173.check_evidence`; its identical canonical mutation campaign is cached after one full reproduction so the file-level parse/rebuild/compare path can be tested without rerunning the same four subprocess mutations. The strict path rejects duplicate JSON keys, non-finite constants, float overflow, recursive type changes, and non-UTC timestamps before comparing with the canonical typed value. Independent physical recomputation uses standard-library `math.fsum` and OLS formulas rather than X173 recomputation helpers.

## Results

- X173 false accepts: **12/12**.
- X178 strict rejections: **12/12**.
- Legal controls accepted by X178: **4/4**.
- Independent arms recomputed: **12/12**.
- Independent maximum relative difference: **0.000e+00** (gate 1e-12).

| mutation | X173 rc | X173 accepted | X178 accepted | X178 rejection |
|---|---:|---|---:|---|
| duplicate_top_level_key | 0 | True | False | AuditError: duplicate JSON key: schema |
| duplicate_nested_key | 0 | True | False | AuditError: duplicate JSON key: run_id |
| duplicate_same_value_key | 0 | True | False | AuditError: duplicate JSON key: schema |
| nan_in_overwritten_duplicate | 0 | True | False | AuditError: non-finite JSON constant: NaN |
| infinity_in_overwritten_duplicate | 0 | True | False | AuditError: non-finite JSON constant: Infinity |
| huge_exponent_in_overwritten_duplicate | 0 | True | False | AuditError: non-finite JSON float: 1e400 |
| int_to_float_coercion | 0 | True | False | AuditError: evidence differs from the canonical typed value |
| bool_to_int_coercion | 0 | True | False | AuditError: evidence differs from the canonical typed value |
| nested_int_to_float_coercion | 0 | True | False | AuditError: evidence differs from the canonical typed value |
| invalid_created_at_string | 0 | True | False | AuditError: created_at must be an ISO-8601 UTC timestamp with an explicit offset |
| nonstring_created_at | 0 | True | False | AuditError: created_at must be an ISO-8601 UTC timestamp with an explicit offset |
| naive_created_at_no_timezone | 0 | True | False | AuditError: created_at must be an ISO-8601 UTC timestamp with an explicit offset |

| legal control | X173 accepted | X178 accepted |
|---|---:|---:|
| canonical | True | True |
| whitespace_only | True | True |
| key_order_only | True | True |
| unicode_escape_only | True | True |

## Severity-ranked findings

| severity | finding | evidence | remediation |
|---|---|---|---|
| BLOCKING | X173 accepts duplicate keys and overwritten non-finite values | `{"classes": ["duplicate_top_level_key", "duplicate_nested_key", "duplicate_same_value_key", "nan_in_overwritten_duplicate", "infinity_in_overwritten_duplicate", "huge_exponent_in_overwritten_duplicate"], "x173_accepted": 6}` | Parse with object_pairs_hook duplicate rejection, parse_constant rejection, and finite-float enforcement before semantic comparison. |
| HIGH | X173 accepts bool/int and int/float type coercion | `{"classes": ["int_to_float_coercion", "bool_to_int_coercion", "nested_int_to_float_coercion"], "x173_accepted": 3}` | Use recursive type-sensitive comparison; reject type changes even when Python equality returns true. |
| HIGH | X173 does not validate created_at semantics | `{"classes": ["invalid_created_at_string", "nonstring_created_at", "naive_created_at_no_timezone"], "x173_accepted": 3}` | Require a parseable ISO-8601 timestamp with explicit UTC offset before rebuilding evidence. |
| MEDIUM | Existing X173 tests assert parsed equality, not the raw JSON contract | `{"baseline_pytest": "73 passed, 0 failed, 0 skipped", "false_accepts": 12}` | Add raw-text mutation tests for duplicate keys, non-finite constants, numeric types, and timestamp validation. |
| LOW | Physical observer conclusion is unchanged by this audit | `{"arms": 12, "independent_max_relative_difference": 0.0}` | Keep all arms non-stationary and diagnostic; require independent force-observer validation before engineering use. |

## Limitations and checks not run

- Same executor and repository; no different-model or human review.
- No solver step, remote job, GPU job, or new physical computation.
- No main-anchor experimental comparison, long-time stationarity, or grid-convergence study.
- Code inspection preceded preregistration; no blind solver prediction is claimed.
- This audit does not replace professional review or sign-off.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x178_x173_evidence_gate_audit.py --check
PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x178_test_x173_evidence_gate_audit.py
```
