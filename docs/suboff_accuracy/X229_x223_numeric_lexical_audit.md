# X229 findings — residual numeric-lexical audit of X223

## Scope

- Target commit: `8573987b63b50a7c53684666f4d6282edeb7e6f3`.
- Target X223 SHA-256: `26705f5ac21678fda03068cc7c0efca5f7dd6ab40155950c6657299efe0eaf55`.
- Deterministic local static audit; 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours.
- Independence limitation: same executor and repository; pending independent review.

## Result

X223 falsely accepted **12/12** predeclared numeric mutations. X229 rejected **12/12**, accepted **6/6** legal serialization controls and **4/4** exact-equality lexical controls.

## Severity-ranked findings

### X229-F1 — HIGH: Mathematically distinct nonzero tokens round to the canonical float

- Evidence: X223 accepted 12/12 precision-loss mutations across protocol.dt, protocol.flow_through_time, and mutations[0].x219.ci95_pct.
- Affected scope: Stationarity evidence can be numerically altered without changing the binary64 value seen by the target comparator.
- Remediation: Retain each float token as Decimal and compare exact decimal values with the canonical recomputed representation.

### X229-F2 — MEDIUM: The target lossless-parser contract rejects range loss but not precision loss

- Evidence: X223 _parse_float converts Decimal to float and returns only the float; all 12 distinct decimal tokens collapse to three canonical floats.
- Affected scope: Any caller that treats load_json_strict as lossless receives an ambiguous numeric representation.
- Remediation: Return a token-preserving numeric wrapper and make exact comparison a separate validation step.

### X229-F3 — MEDIUM: Existing numeric tests cover zero underflow and signed zero but not nonzero precision loss

- Evidence: The X223 suite passes while 12/12 predeclared nonzero precision-loss mutations are accepted.
- Affected scope: Regression coverage can remain green while scientific evidence tokens are silently changed.
- Remediation: Add nonzero precision-loss mutations plus exact-equality lexical controls for each audited field.

## Mutation evidence

| Field | Canonical token | Mutated token | X223 | X229 |
|---|---|---|---:|---:|
| `protocol.dt` | `0.5` | `0.5000000000000000000000000000000000000001` | accepted | rejected |
| `protocol.dt` | `0.5` | `0.5000000000000000000000000000000000000002` | accepted | rejected |
| `protocol.dt` | `0.5` | `0.5000000000000000000000000000000000000003` | accepted | rejected |
| `protocol.dt` | `0.5` | `0.5000000000000000000000000000000000000004` | accepted | rejected |
| `protocol.flow_through_time` | `100.0` | `100.0000000000000000000000000000000000000001` | accepted | rejected |
| `protocol.flow_through_time` | `100.0` | `100.0000000000000000000000000000000000000002` | accepted | rejected |
| `protocol.flow_through_time` | `100.0` | `100.0000000000000000000000000000000000000003` | accepted | rejected |
| `protocol.flow_through_time` | `100.0` | `100.0000000000000000000000000000000000000004` | accepted | rejected |
| `mutations[0].x219.ci95_pct` | `10.8369` | `10.8369000000000000000000000000000000000001` | accepted | rejected |
| `mutations[0].x219.ci95_pct` | `10.8369` | `10.8369000000000000000000000000000000000002` | accepted | rejected |
| `mutations[0].x219.ci95_pct` | `10.8369` | `10.8369000000000000000000000000000000000003` | accepted | rejected |
| `mutations[0].x219.ci95_pct` | `10.8369` | `10.8369000000000000000000000000000000000004` | accepted | rejected |

## Legal serialization controls

| Control | X223 | X229 |
|---|---:|---:|
| `canonical` | accepted | accepted |
| `sorted_keys` | accepted | accepted |
| `compact_json` | accepted | accepted |
| `indent_four` | accepted | accepted |
| `ascii_escapes` | accepted | accepted |
| `extra_trailing_newline` | accepted | accepted |

## Exact-equality lexical controls

| Control | Canonical token | Alternate token | X229 |
|---|---|---|---:|
| `protocol.dt:exponent` | `0.5` | `5e-1` | accepted |
| `protocol.dt:trailing_zeros` | `0.5` | `0.5000000000000000000000000000000000000000` | accepted |
| `protocol.flow_through_time:exponent` | `100.0` | `1e2` | accepted |
| `mutations[0].x219.ci95_pct:exponent` | `10.8369` | `1.083690000000000000000000000000000000000e1` | accepted |

## Strict loader negatives

| Case | X223 | X229 |
|---|---:|---:|
| `duplicate_key` | rejected | rejected |
| `nan` | rejected | rejected |
| `infinity` | rejected | rejected |
| `negative_infinity` | rejected | rejected |
| `overflow_float` | rejected | rejected |
| `positive_underflow` | rejected | rejected |
| `negative_underflow` | rejected | rejected |

## Signed-zero evidence controls

| Case | X223 | X229 |
|---|---:|---:|
| `summary.node_hours:negative_zero` | rejected | rejected |

## Checks not run

- different-model independent review
- physical solver replay
- grid or time-step convergence replay
- experimental C_T accuracy and engineering acceptance
- filesystem, concurrency, retry, permission, and rollback tests
- full-repository test suite

## Disposition

**REQUEST_CHANGES_TO_X223_NUMERIC_CHECKER_BEFORE_REUSE; X229 companion gate pending independent review**.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
