# X226 — exact input-ratio audit of X221

- Reviewed target commit: `76b72bb2deaf0ed077700f5e7b6629f79e17de5d`
- Preregistration: `2026-12-30T18:10:06.396693+00:00`
- Corrected predeclaration: `2026-12-30T18:12:06.578832+00:00`
- Scope: deterministic local numerical audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same executor; independent review not run.

## Result

X221 falsely accepted **4/4** histories with only seven complete FTT blocks. The exact input-ratio reference found seven blocks in **4/4** cases. X226 rejected **4/4** and accepted **6/6** legal controls.

## Method

Each mutation holds a constant positive C_T history with 20 warm-up steps and 80 post-warm-up samples. Only the pair `(flow_through_time, dt)` changes. In every mutation the exact rational ratio of the two input floats is above 10, while the floating-point quotient is exactly 10.0. X221 counts blocks from the rounded quotient; X226 constructs `Fraction.from_float(flow_through_time) / Fraction.from_float(dt)` directly and rejects any block-count or boundary mismatch.

## Mutation results

| Case | float quotient | exact ratio | X221 blocks | X221 stationary | Reference blocks | X226 stationary |
|---|---:|---|---:|---|---:|---|
| rounded_quotient_10_case_1 | 10.0 | 45035996273704952/4503599627370495 | 8 | True | 7 | False |
| rounded_quotient_10_case_2 | 10.0 | 90071992547409872/9007199254740987 | 8 | True | 7 | False |
| rounded_quotient_10_case_3 | 10.0 | 22517998136852492/2251799813685249 | 8 | True | 7 | False |
| rounded_quotient_10_case_4 | 10.0 | 45035996273704992/4503599627370499 | 8 | True | 7 | False |

## Legal controls

| Control | X221 stationary | X226 stationary | Exact-ratio match |
|---|---|---|---|
| canonical_integer_10 | True | True | True |
| canonical_scaled_integer_20_2 | True | True | True |
| canonical_fractional_7p5 | True | True | True |
| canonical_nonunit_fractional_15_2 | True | True | True |
| low_scale_integer_10 | True | True | True |
| float32_fractional_7p5 | True | True | True |

## Severity-ranked finding

### F1 — HIGH: quotient rounding defeats the exact-block claim

X221 computes `steps_per_ftt = flow_through_time / dt` in floating point and only then applies `Fraction.from_float`. The four predeclared input pairs demonstrate that this can change an exact ratio above 10 into 10.0, allowing an eighth block that does not exist in the input semantics.

- Affected scope: stationarity evidence and SP1 error-budget eligibility.
- Remediation: derive the rational ratio directly from both validated inputs; keep the existing scale normalization and statistical tests unchanged.
- Reproduction: run `python3 tools/suboff_accuracy/x226_x221_input_ratio_audit.py --check`.

## Limits and disposition

- Disposition: `REQUEST_CHANGES_TO_X221_INPUT_RATIO_VALIDATION_BEFORE_REUSE`.
- No physical C_T accuracy, grid convergence, high-Re run, or experimental comparison was performed.
- `<3%` versus experiment is not evaluated.
- The X226 companion gate is a new-file proposal pending independent review.
