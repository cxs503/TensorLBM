# Extreme-scale no-LAPACK inverse rescaling

## Problem

`tensorlbm.linalg_safe.inverse_f64` equilibrates a matrix, inverts the balanced
matrix with elementary torch operations, and then maps the inverse back with
`inverse / column_scale / row_scale`.  The two sequential divisions can
overflow even when the final float64 inverse is representable.  This falsely
rejects valid matrices on wheels without LAPACK.

## Reproduction

The fixed family uses finite float64 matrices with row scales near `2^1023`
and column scales near `2^-1022`.  The balanced matrices are nonsingular but
ill-conditioned enough that the old intermediate exceeds the float64 range.
The reference inverse is recomputed independently with 80-digit decimal
equilibrated Gauss-Jordan elimination.  LAPACK entry points are fault-injected
as unavailable; the measured path is the real pure-torch fallback.

| Metric | Predeclared limit | Observed |
|---|---:|---:|
| Legacy counterexample rescaling failures | 3 | 3 |
| Fixed counterexamples accepted | 3 | 3 |
| Fixed family accepted | 100 | 100 |
| Maximum relative Frobenius error | <= 1e-12 | 5.684237806060323e-13 |
| Maximum equilibrated two-sided residual | < 1e-10 | 2.0008883439004421e-11 |

The reference qualification is the stored float64 matrix itself, inverted by
an independent 80-digit decimal algorithm.  These are numerical regression
references, not experimental SUBOFF data.

## Fix

`_rescale_matrix` decomposes the matrix and both diagonal scale vectors with
`frexp`, combines their binary exponents, and applies the result once with
`ldexp`.  The same helper protects the two-sided residual calculation.  The
public tolerance and fail-closed behavior are unchanged.

## Scope and limitations

- The evidence covers small dense matrices and the no-LAPACK inverse fallback.
- It does not establish SUBOFF engineering accuracy or production performance.
- Independent verification has not been run; the implementation is pending
  independent review.
- This numerical software does not replace professional engineering review or
  statutory approval for safety-critical ship calculations.

## Test evidence

The new regression file and the existing inverse, tolerance-contract, and
rank-boundary suites were run together: `158 passed, 1 warning in 26.07s`.
The warning is an existing unknown pytest configuration option.  The complete
log is stored beside this file.
