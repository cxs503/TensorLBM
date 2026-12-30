# X220 residual numeric-representation audit of X215

- Reviewed target commit: `927f2fdd152f37eea5d96cd3e2776faf34977886`
- Preregistration: `2026-12-30T17:32:56.895373+00:00`
- Scope: deterministic container-only numeric audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; X220 is pending independent review.

## Result

X215 falsely accepted **12/12** predeclared numeric mutations. X220 rejected **12/12** and accepted **6/6** legal controls.

## Severity-ranked findings

### F1 — HIGH: Non-zero decimal tokens can underflow to canonical zero

- Evidence: X215 accepted 6/6 underflow mutations across node_hours, flow_through, and min_window_fraction.
- Affected scope: Zero resource accounts and physical timing fields can hide mathematically non-zero values.
- Remediation: Parse floats through Decimal and reject non-zero values that convert to 0.0.

### F2 — MEDIUM: Float equality does not distinguish signed zero

- Evidence: X215 accepted 6/6 signed-zero mutations because -0.0 == 0.0 in Python.
- Affected scope: Canonical evidence can change float bit pattern without detection.
- Remediation: Compare finite floats by their IEEE-754 bit patterns.

### F3 — MEDIUM: The strict-loader contract omits underflow

- Evidence: X215 load_json_strict accepted 1e-9999 and -1e-9999 while rejecting overflow 1e999.
- Affected scope: Callers cannot rely on the loader for lossless numeric evidence parsing.
- Remediation: Document and enforce both overflow and underflow rejection.

## Mutation evidence

| Field | Token | X215 | X220 |
|---|---|---:|---:|
| `summary.node_hours` | `1e-9999` | accepted | rejected |
| `summary.node_hours` | `-1e-9999` | accepted | rejected |
| `summary.node_hours` | `-0.0` | accepted | rejected |
| `summary.node_hours` | `-0e-9999` | accepted | rejected |
| `mutations[4].x201.flow_through` | `1e-9999` | accepted | rejected |
| `mutations[4].x201.flow_through` | `-1e-9999` | accepted | rejected |
| `mutations[4].x201.flow_through` | `-0.0` | accepted | rejected |
| `mutations[4].x201.flow_through` | `-0e-9999` | accepted | rejected |
| `mutations[11].overrides.min_window_fraction` | `1e-9999` | accepted | rejected |
| `mutations[11].overrides.min_window_fraction` | `-1e-9999` | accepted | rejected |
| `mutations[11].overrides.min_window_fraction` | `-0.0` | accepted | rejected |
| `mutations[11].overrides.min_window_fraction` | `-0e-9999` | accepted | rejected |

## Legal controls

| Control | X215 | X220 |
|---|---:|---:|
| `canonical` | accepted | accepted |
| `sorted_keys` | accepted | accepted |
| `compact_json` | accepted | accepted |
| `indent_four` | accepted | accepted |
| `ascii_escapes` | accepted | accepted |
| `extra_trailing_newline` | accepted | accepted |

## Strict loader negatives

| Case | X215 | X220 |
|---|---:|---:|
| `duplicate_key` | rejected | rejected |
| `nan` | rejected | rejected |
| `infinity` | rejected | rejected |
| `negative_infinity` | rejected | rejected |
| `overflow_float` | rejected | rejected |
| `positive_underflow` | accepted | rejected |
| `negative_underflow` | accepted | rejected |

## Checks not run

- No solver step or physical C_T computation.
- No remote or GPU job.
- No full-repository test suite.
- No different-model independent review.
- No filesystem permission, symlink, concurrent-writer, retry, or rollback testing.

## Disposition

**REQUEST_CHANGES_TO_X215_NUMERIC_CHECKER_BEFORE_REUSE**. The X220 checker is a repair proposal only; no existing file or test assertion was modified.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
