# Two-sided inverse residual fail-closed fix

**DONE — inverse_f64 rejected 200/200 exact singular matrices after a two-sided residual fix; 300/300 fallback inverses stayed below 3.11e-16 relative error.**

## 1. Problem and contract

`tensorlbm.linalg_safe.inverse_f64` promises a numerically verified float64 inverse. Before this change it verified only the left identity residual `M @ M^-1 - I`. A broken backend can therefore return a huge, non-inverse candidate whose left product cancels while the right product does not.

The fixed regression matrix is

```text
[[-5,  5, -3],
 [ 1, -1,  1],
 [-3,  3, -1]]
```

Its exact rank is 2. The captured garbage candidate has maximum absolute entry 3602879701896398, left residual 0, and right residual 1.25. The legacy one-sided gate accepts it; the fixed public API rejects it.

## 2. Method

- Changed the internal residual to the maximum of the left and right identity residuals in the max norm.
- Kept the existing backend order: verified torch inverse, verified NumPy inverse, then pure-torch partial-pivoting Gaussian elimination.
- Added a deterministic adversarial audit with an exact rational rank check, 200 exactly singular integer matrices, 300 well-conditioned matrices with both LAPACK inverse entry points disabled, and the D3Q19 MRT matrix.
- Added a strict report validator and mutation tests so relaxed thresholds or incomplete batches cannot pass.

## 3. Results

| Check | Result | Threshold |
|---|---:|---:|
| Fixed singular matrix exact rank | 2 | rank < 3 |
| Fixed candidate left residual | 0 | legacy accept < 1.0e-10 |
| Fixed candidate right residual | 1.25 | must be >= 1 |
| Fixed public API rejection | True | true |
| Exact singular batch rejected | 200/200 | all |
| Exact rank deficiency confirmed | 200/200 | all |
| Well-conditioned fallback completed | 300/300 | all |
| Max relative Frobenius error | 3.1090169048485233e-16 | <= 1.0e-12 |
| Max two-sided residual | 1.5085161893120389e-15 | <= 1.0e-10 |
| D3Q19 relative Frobenius error | 3.0411610252840877e-16 | <= 1.0e-12 |
| D3Q19 two-sided residual | 6.6613381477509392e-16 | <= 1.0e-10 |

The maximum relative Frobenius error is 3.109e-16, far below 3%. The singular cases have no numerical reference inverse; their acceptance criterion is exact rank deficiency plus fail-closed rejection.

## 4. Reproduction

```bash
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 benchmarks/theme_siteadapt_1229_2009_64_inverse_residual_audit.py \
  --output docs/theme-siteadapt-1229-2009-64/inverse_residual_evidence.json

PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  pytest -q tests/test_theme_siteadapt_1229_2009_64_inverse_residual.py
```

Observed exit codes: audit `0`; new tests `0` with `23 passed`. The final post-rebase regression run covering the new tests, the existing linalg fallback suite, and two consumer tests exited `0` with `43 passed`. An earlier combined run that also included the rank-fallback suite exited `0` with `68 passed`. Both pytest runs emitted one third-party deprecation warning.

## 5. Notes and limitations

- The fix is local and does not change the public signature or backend order.
- The audit runs on the CPU runner only; no remote job was needed.
- No field plot is included because this is a small-matrix numerical contract audit; the relevant evidence is the residual/error table and machine-readable JSON.
- Independent review is pending.

## 6. Evidence

- `docs/theme-siteadapt-1229-2009-64/inverse_residual_evidence.json`
- `benchmarks/theme_siteadapt_1229_2009_64_inverse_residual_audit.py`
- `tests/test_theme_siteadapt_1229_2009_64_inverse_residual.py`
