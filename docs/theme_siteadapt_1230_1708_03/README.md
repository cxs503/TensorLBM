# Inverse equilibration underflow guard

**Status:** implementation complete, pending independent verification.  This is a numerical library regression, not SUBOFF engineering acceptance.

## 1. Case and contract

`tensorlbm.linalg_safe.inverse_f64` equilibrates a matrix before checking or computing its inverse.  If row normalization maps a nonzero float64 entry to zero, the balanced matrix is different from the input.  The previous residual could then certify a finite wrong inverse because it checked the same lossy balanced matrix.

A representative predeclared input is

```text
[[8.98846567431158e+307, 2.2250738585072014e-308], [2.2250738585072014e-308, 2.2250738585072014e-308]]
```

The independent reference is an 80-digit Decimal Gauss-Jordan inverse of the stored float64 entries.  It is a numerical regression reference, not experimental data.

## 2. Method

1. Reproduce the 12 deterministic underflow cases against the unguarded current source.
2. Recompute each reference inverse independently at 80 decimal digits.
3. Add a fail-closed guard when equilibration maps any original nonzero entry to zero.
4. Re-run the 12 cases and the original 3 counterexamples plus 100-case extreme-scale family.
5. Run the new regression tests together with the existing inverse, rank, audit, and no-LAPACK import tests.

## 3. Results

| Metric | Before | After | Predeclared criterion |
|---|---:|---:|---:|
| New finite returns | 12/12 | 0/12 | 0/12 |
| New false accepts | 12/12 | 0/12 | 0/12 |
| New runtime-error rejections | 0/12 | 12/12 | 12/12 |
| Original counterexamples accepted | 3/3 | 3/3 | 3/3 |
| Original scale family accepted | 100/100 | 100/100 | 100/100 |
| Maximum relative Frobenius error | 5.684237806060323e-13 | 5.684237806060323e-13 | <= 1e-12 |
| Maximum equilibrated residual | 2.0008883439004421e-11 | 2.0008883439004421e-11 | < 1e-10 |
| Pytest | n/a | 138 + 156 = 294 passed, 2 warnings | no failures |

For every unguarded new case, the independent original-space left residual was `1.0` and the key inverse-element relative error was `1.0`, while the old equilibrated residual was `0.0`.  After the guard, all 12 cases fail closed and the original 103 numerical cases remain within the predeclared bounds.

### Evidence refresh after source change

The pre-existing inverse-scale evidence is SHA-256-bound to `linalg_safe.py`.  The first extra test run therefore failed one hash-consistency assertion because the archived verdict still referred to the unguarded source.  The failure output is preserved in `pytest_inverse_extra_stale_hash.txt`.  The unchanged benchmark was re-run, its `after.json` and `verdict.json` were refreshed from raw output, and the extra suite then passed.  No test assertion or tolerance was changed.

## 4. Figures

No field cloud is included because this task does not run a flow field.  The relevant comparison is the before/after numerical table above; raw per-case matrices and metrics are in `before.json` and `after.json`.

## 5. Limitations and notes

- The guard is deliberately conservative: it rejects the 12 valid-inverse cases rather than recovering them.
- The reference inverses are high-precision inverses of stored float64 matrices, not experimental measurements.
- No production SUBOFF run, remote wheel test, or experimental drag comparison was performed.
- This work does not replace professional review or statutory approval for safety-critical ship calculations.

## 6. Error judgment

| Quantity | Reference | Observed after guard | Criterion | Answer |
|---|---|---:|---:|---|
| Original relative Frobenius error | 80-digit Decimal inverse | 5.684237806060323e-13 | <= 1e-12 | within criterion |
| Original equilibrated residual | balanced-space identity | 2.0008883439004421e-11 | < 1e-10 | within criterion |
| New false accepts | independent raw-matrix residuals | 0/12 | 0/12 | criterion met |
| Physical drag error | none | n/a | experimental benchmark | not applicable |

The numerical reference error is far below 3%, but the governing acceptance criterion is the stricter `1e-12` regression bound.  No claim is made that a physical SUBOFF result is within 3% of experiment.

## 7. Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme_siteadapt_1230_1708_03_inverse_underflow_guard.py --check
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_siteadapt_1230_1708_03_inverse_underflow_guard.py
```
