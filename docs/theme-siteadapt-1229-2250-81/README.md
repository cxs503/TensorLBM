# No-LAPACK Jacobi convergence A/B regression

## Scope

This regression compares the pre-fix Jacobi rotation expression with the
production fallback on identical fixed-seed matrices. It targets the
observed `tau * tau` overflow that produced zero tangents while still
counting rotations toward the 50-sweep cap. It does not claim to remove
all LAPACK rank disagreements at explicit roundoff-scale tolerances.

## Predeclared gates

- `min_legacy_sweep_cap_hits`: `500`
- `max_production_sweep_cap_hits`: `0`
- `max_old_new_max_abs_diff`: `0.0`
- `max_rank_mismatch_delta`: `0`
- `max_production_to_legacy_sweep_ratio`: `0.6`
- `min_legacy_overflow_rotations`: `1`

## Results

| family | cases | legacy cap hits | production cap hits | legacy sweeps | production sweeps | legacy rank mismatches | production rank mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| random_full | 500 | 185 | 0 | 10873 | 4307 | 0 | 0 |
| exact_rank_deficient | 500 | 135 | 0 | 9088 | 4021 | 194 | 194 |
| near_correlated | 500 | 156 | 0 | 9806 | 4109 | 15 | 15 |
| non_square_scaled | 500 | 107 | 0 | 7124 | 3061 | 0 | 0 |

- Total legacy/production sweep-cap hits: `583` / `0`.
- Total legacy/production sweeps: `36891` / `15498` (ratio `0.420102`).
- Legacy overflow rotations: `81177`; zero-tangent rotations: `81177`.
- Maximum old/new singular-value absolute difference: `0.0`; bitwise-equal cases: `2000/2000`.
- Rank-mismatch delta (production minus legacy): `0`.
- Overall gate result: `PASS`.

## Interpretation limits

The reference uses the active LAPACK backend. Exact rank agreement is
not expected for singular values at an explicit roundoff-scale cutoff;
those disagreements are recorded rather than hidden. No figure is
included because this is a numerical-kernel regression with no physical
field. A passing result establishes removal of the sweep-cap defect on
the declared matrix families, not general SVD accuracy or wheel
portability.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 benchmarks/theme_siteadapt_1229_2250_81_jacobi_convergence.py \
  --output docs/theme-siteadapt-1229-2250-81/jacobi_convergence.json \
  --markdown docs/theme-siteadapt-1229-2250-81/README.md

PYTHONPATH=src python3 benchmarks/theme_siteadapt_1229_2250_81_jacobi_convergence.py \
  --check docs/theme-siteadapt-1229-2250-81/jacobi_convergence.json
```
