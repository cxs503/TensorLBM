# Roundoff-aware no-LAPACK rank boundary remediation

## Scope

This numerical-kernel change protects moment-matrix rank assertions used by the SUBOFF production chain when a torch wheel has no LAPACK. It does not change the compatibility `linalg_safe.rank_f64` contract.

## Method

Four fixed-seed families (500 cases each) cover random full-rank, exact rank-deficient, near-correlated, and non-square scaled matrices. Two deterministic 2x2 cases sit at the default tolerance boundary. Singular values are independently recomputed with `np.longdouble` Jacobi; rank is judged with the declared float64 roundoff policy. The previous LAPACK and pure-torch rank helpers are A/B controls.

## Results

| quantity | value |
|---|---:|
| total cases | 2002 |
| robust normal/reference mismatches | 0 |
| robust fallback/reference mismatches | 0 |
| robust normal/fallback mismatches | 0 |
| legacy LAPACK/reference mismatches | 445 |
| legacy fallback/reference mismatches | 337 |
| targeted legacy backend flips | 2/2 |
| sweep-cap hits | 0 |
| max absolute singular-value error | 508168446.72864985 |
| max fallback relative error, sigma >= sigma_max/1000 | 2.7396766483080436e-14 |

## Interpretation limits

The reference is numerical, not experimental. Exact rank at a roundoff boundary is not a physical observable; the conservative policy treats values within one additional roundoff band as unresolved. No figure is included because this is a numerical-kernel regression with no physical field. These results do not establish general SVD accuracy for large or ill-conditioned matrices beyond the declared families.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 benchmarks/theme_siteadapt_1230_0753_29_rank_boundary.py \
  --output docs/theme-siteadapt-1230-0753-29/results.json \
  --markdown docs/theme-siteadapt-1230-0753-29/README.md
PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_0753_29_rank_boundary.py \
  --check docs/theme-siteadapt-1230-0753-29/results.json
```
