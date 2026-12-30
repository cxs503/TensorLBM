# X215 — adversarial audit of the X210 evidence checker

- Reviewed target commit: `cef72cc386bc1776591226d97ddaa81d1729ceb2`
- Preregistration: `2026-12-30T17:01:05.449241+00:00`
- Scope: deterministic container-only serialization audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; the strict comparator is pending independent review.

## Result

X210 falsely accepted **12/12** predeclared evidence mutations. X215 rejected **12/12** and accepted **6/6** legal controls.

## Severity-ranked findings

### F1 — HIGH: X210 accepts duplicate keys and hidden non-finite JSON numbers

- Evidence: Eight predeclared serialization mutations returned rc=0 in X210 --check.
- Affected scope: Any evidence pipeline that treats X210 --check as proof of unambiguous, finite JSON.
- Remediation: Reject duplicate decoded keys and non-finite constants/numbers during parsing.

### F2 — HIGH: X210 --check never reads or compares the Markdown artifact

- Evidence: Appending an unverified claim and emptying the Markdown both returned rc=0.
- Affected scope: Published audit narratives can diverge from the machine-checked JSON without detection.
- Remediation: Recompute and compare both JSON and Markdown artifacts.

### F3 — HIGH: Python equality coerces booleans and floats in evidence comparisons

- Evidence: schema_version=true and solver_steps=false matched integer 1 and 0 respectively.
- Affected scope: Resource accounts and schema versions can change type while --check still returns success.
- Remediation: Use recursive type-strict equality for committed evidence.

### F4 — MEDIUM: The --check help text overstates the verified artifact scope

- Evidence: The help says committed evidence, but the implementation reads only OUT_JSON.
- Affected scope: Users may infer that the human-readable report is covered by the reproducibility gate.
- Remediation: Either verify both artifacts or narrow the documented claim.

## Mutation evidence

| Mutation | X210 rc | X215 |
|---|---:|---|
| `duplicate_top_level_same_value` | 0 | rejected |
| `duplicate_top_level_shadowed_value` | 0 | rejected |
| `duplicate_nested_shadowed_value` | 0 | rejected |
| `duplicate_unicode_escaped_key` | 0 | rejected |
| `hidden_nan_in_shadowed_duplicate` | 0 | rejected |
| `hidden_infinity_in_shadowed_duplicate` | 0 | rejected |
| `hidden_negative_infinity_in_shadowed_duplicate` | 0 | rejected |
| `hidden_overflow_float_in_shadowed_duplicate` | 0 | rejected |
| `markdown_appended_claim` | 0 | rejected |
| `markdown_emptied` | 0 | rejected |
| `schema_version_boolean` | 0 | rejected |
| `solver_steps_boolean` | 0 | rejected |

## Legal controls

| Control | X210 rc | X215 |
|---|---:|---|
| `canonical` | 0 | accepted |
| `sorted_keys` | 0 | accepted |
| `compact_json` | 0 | accepted |
| `indent_four` | 0 | accepted |
| `ascii_escapes` | 0 | accepted |
| `extra_trailing_newline` | 0 | accepted |

## Strict JSON loader negatives

| Case | X215 |
|---|---|
| `duplicate_key` | rejected |
| `nan` | rejected |
| `infinity` | rejected |
| `overflow_float` | rejected |

## Checks not run

- No solver step or physical C_T computation.
- No remote or GPU job.
- No full-repository test suite.
- No different-model independent review.
- No filesystem permission, symlink, concurrent-writer, retry, or rollback testing.

## Disposition

**REQUEST_CHANGES_TO_X210_EVIDENCE_CHECKER_BEFORE_REUSE**. The X215 checker is a repair proposal only; no existing file or test assertion was modified.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
