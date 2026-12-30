# X225 residual numeric-lexical audit of X220

- Reviewed target commit: `7794a22cf1461b2a4cbda150159d441191941cec`
- Preregistration: `2026-12-30T18:04:19.124004+00:00`
- Scope: deterministic local static audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; X225 is pending independent review.

## Decision and experimental design

- Decision: whether X220 can be reused as a lossless numeric evidence gate for SUBOFF evidence.
- Alternatives: canonical float preservation versus silent acceptance of mathematically distinct decimals.
- Baseline/control: canonical X220 JSON/Markdown and exact-value lexical variants.
- Predeclared thresholds: 12/12 X220 false accepts, 12/12 X225 rejections, 10/10 legal-control accepts, pytest >=30, 0 remote jobs.
- Stopping rule: one deterministic execution of the frozen matrix; mismatches are reported without retuning.
- Variables/confounders: only one numeric token changes; canonical field inspection and float-equivalence pilot checks are disclosed.
- Repetition rationale: exhaustive deterministic parser matrix, not statistical sampling.
- Analysis: exact counts plus per-case Decimal value, float value, float bits, and validator error.

## Result

X220 falsely accepted **12/12** predeclared numeric-lexical mutations. X225 rejected **12/12** and accepted **10/10** legal controls.

## Severity-ranked findings

### F1 — HIGH: Mathematically distinct decimals are accepted after float rounding

- Evidence: X220 accepted 12/12 predeclared tokens whose exact Decimal value differs from the canonical token while their float bits are identical.
- Affected scope: dt, flow-through time, and CI95 evidence can be changed without detection before entering SUBOFF stationarity and error-budget decisions.
- Remediation: Preserve Decimal tokens and require exact decimal equality to the canonical float repr in addition to float-bit equality.

### F2 — MEDIUM: The lossless-parser contract only rejects range loss, not precision loss

- Evidence: X220 load_json_strict rejects underflow and overflow but returns the same float for all 12 mathematically distinct nonzero tokens.
- Affected scope: Callers cannot rely on X220 load_json_strict for lossless numeric evidence parsing.
- Remediation: Return Decimal from parse_float and defer exact-value comparison to the evidence comparator; retain overflow/underflow rejection.

### F3 — MEDIUM: Existing numeric tests do not cover nonzero precision-loss mutations

- Evidence: The X220 suite covers zero underflow and signed zero but passes while 12/12 nonzero precision-loss mutations are accepted.
- Affected scope: Regression protection is incomplete for all nonzero float fields in the evidence schema.
- Remediation: Add exact-decimal positive controls and same-float/different-decimal negative controls for representative nonzero fields.

## Mutation evidence

| Field | Token | Exact Decimal | Float bits | X220 | X225 |
|---|---|---:|---|---:|---:|
| `base_case.dt` | `0.50000000000000001` | `0.50000000000000001` | `3fe0000000000000` | accepted | rejected |
| `base_case.dt` | `5.0000000000000001e-1` | `0.50000000000000001` | `3fe0000000000000` | accepted | rejected |
| `base_case.dt` | `0.500000000000000011` | `0.500000000000000011` | `3fe0000000000000` | accepted | rejected |
| `base_case.dt` | `0.5000000000000000100` | `0.5000000000000000100` | `3fe0000000000000` | accepted | rejected |
| `mutations[0].x201.flow_through` | `15.0000000000000001` | `15.0000000000000001` | `402e000000000000` | accepted | rejected |
| `mutations[0].x201.flow_through` | `15.00000000000000001` | `15.00000000000000001` | `402e000000000000` | accepted | rejected |
| `mutations[0].x201.flow_through` | `1.50000000000000001e1` | `15.0000000000000001` | `402e000000000000` | accepted | rejected |
| `mutations[0].x201.flow_through` | `150000000000000001e-16` | `15.0000000000000001` | `402e000000000000` | accepted | rejected |
| `canonical_regression[2].x210_ci95_pct` | `2.7517000000000001` | `2.7517000000000001` | `4006037b4a2339c1` | accepted | rejected |
| `canonical_regression[2].x210_ci95_pct` | `2.75170000000000001` | `2.75170000000000001` | `4006037b4a2339c1` | accepted | rejected |
| `canonical_regression[2].x210_ci95_pct` | `2.751700000000000001` | `2.751700000000000001` | `4006037b4a2339c1` | accepted | rejected |
| `canonical_regression[2].x210_ci95_pct` | `27517000000000001e-16` | `2.7517000000000001` | `4006037b4a2339c1` | accepted | rejected |

## Legal controls

| Control | X220 | X225 |
|---|---:|---:|
| `canonical` | accepted | accepted |
| `sorted_keys` | accepted | accepted |
| `compact_json` | accepted | accepted |
| `indent_four` | accepted | accepted |
| `ascii_escapes` | accepted | accepted |
| `extra_trailing_newline` | accepted | accepted |
| `exact_dt_scientific` | accepted | accepted |
| `exact_flow_through_scientific` | accepted | accepted |
| `exact_ci95_trailing_zero` | accepted | accepted |
| `exact_zero_exponent` | accepted | accepted |

## Strict loader negatives

| Case | X220 | X225 |
|---|---:|---:|
| `duplicate_key` | rejected | rejected |
| `nan` | rejected | rejected |
| `infinity` | rejected | rejected |
| `negative_infinity` | rejected | rejected |
| `overflow_float` | rejected | rejected |
| `positive_underflow` | rejected | rejected |
| `negative_underflow` | rejected | rejected |

## Checks not run

- No solver step or physical C_T computation.
- No remote or GPU job.
- No full-repository test suite.
- No different-model independent review.
- No filesystem permission, symlink, concurrent-writer, retry, or rollback testing.

## Overstated claims

- X220 strict validation does not establish lossless nonzero numeric representation because precision-loss rounding is accepted.
- No engineering-acceptance or experimental-accuracy claim is made by this audit.

## Disposition

**REQUEST_CHANGES_TO_X220_NUMERIC_CHECKER_BEFORE_REUSE**. The X225 checker is a repair proposal only; no existing file or test assertion was modified.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
