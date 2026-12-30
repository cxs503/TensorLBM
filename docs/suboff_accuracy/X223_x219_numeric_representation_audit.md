# X223 residual numeric-representation audit of X219

- Reviewed target commit: `f7d09564083fa2051e64621773e94785082563f6`
- Preregistration: `2026-12-30T17:51:58.802458+00:00`
- Scope: deterministic local static audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; X223 is pending independent review.

## Result

X219 falsely accepted **12/12** predeclared numeric mutations. X223 rejected **12/12** and accepted **6/6** legal controls.

## Severity-ranked findings

### X223-F1 — HIGH: Non-zero decimal tokens can underflow to canonical zero

- Evidence: X219 accepted 6/6 underflow mutations across node_hours, x213.ci95_pct, and x219.half_metric_pct.
- Affected scope: Zero resource accounts and stationarity metrics can hide mathematically non-zero values.
- Remediation: Parse floats through Decimal and reject non-zero values that convert to 0.0.

### X223-F2 — MEDIUM: Float equality does not distinguish signed zero

- Evidence: X219 accepted 6/6 signed-zero mutations because -0.0 == 0.0 in Python.
- Affected scope: Canonical evidence can change float bit pattern without detection.
- Remediation: Compare finite floats by their IEEE-754 bit patterns.

### X223-F3 — MEDIUM: The strict-loader contract omits underflow

- Evidence: X219 load_json_strict accepted 1e-9999 and -1e-9999 while rejecting overflow 1e999.
- Affected scope: Callers cannot rely on the loader for lossless numeric evidence parsing.
- Remediation: Document and enforce both overflow and underflow rejection.

## Mutation evidence

| Field | Token | X219 | X223 |
|---|---|---:|---:|
| `summary.node_hours` | `1e-9999` | accepted | rejected |
| `summary.node_hours` | `-1e-9999` | accepted | rejected |
| `summary.node_hours` | `-0.0` | accepted | rejected |
| `summary.node_hours` | `-0e-9999` | accepted | rejected |
| `mutations[0].x213.ci95_pct` | `1e-9999` | accepted | rejected |
| `mutations[0].x213.ci95_pct` | `-1e-9999` | accepted | rejected |
| `mutations[0].x213.ci95_pct` | `-0.0` | accepted | rejected |
| `mutations[0].x213.ci95_pct` | `-0e-9999` | accepted | rejected |
| `mutations[0].x219.half_metric_pct` | `1e-9999` | accepted | rejected |
| `mutations[0].x219.half_metric_pct` | `-1e-9999` | accepted | rejected |
| `mutations[0].x219.half_metric_pct` | `-0.0` | accepted | rejected |
| `mutations[0].x219.half_metric_pct` | `-0e-9999` | accepted | rejected |

## Legal controls

| Control | X219 | X223 |
|---|---:|---:|
| `canonical` | accepted | accepted |
| `sorted_keys` | accepted | accepted |
| `compact_json` | accepted | accepted |
| `indent_four` | accepted | accepted |
| `ascii_escapes` | accepted | accepted |
| `extra_trailing_newline` | accepted | accepted |

## Strict loader negatives

| Case | X219 | X223 |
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

**REQUEST_CHANGES_TO_X219_NUMERIC_CHECKER_BEFORE_REUSE**. The X223 checker is a repair proposal only; no existing file or test assertion was modified.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
