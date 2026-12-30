# Extreme-scale numerical rank regression

## Case and contract

The production rank helper accepts finite real float64 matrices and returns
a numerical rank using a conservative roundoff band.  The pre-fix path sent
the original matrix to SVD.  A finite matrix can nevertheless have an
unrepresentable largest singular value, while subnormal inputs can lose
smaller singular values and the cutoff to underflow.  Either failure can
silently turn a nonzero matrix into rank zero or a lower rank.

## Predeclared decision and method

Normalize only matrices whose scale can overflow the SVD result or lose
subnormal singular values.  Ordinary-scale inputs keep the existing path.
The control reproduces the pre-fix implementation.  The independent
reference uses NumPy SVD after max-absolute normalization and the same
declared roundoff policy.  Twelve targeted matrices also have analytic
ranks; 128 fixed-seed dyadic bases are scaled by eight binary exponents.

## Results

| quantity | value |
|---|---:|
| targeted cases | 12 |
| targeted normal mismatches | 0 |
| targeted fallback mismatches | 0 |
| targeted legacy errors | 7 |
| fixed-seed scale cases | 1024 |
| scale normal mismatches | 0 |
| scale fallback mismatches | 0 |
| scale normal/fallback mismatches | 0 |
| scale legacy errors | 26 |

### Targeted cases

| case | expected | reference | normal | fallback | legacy |
|---|---:|---:|---:|---:|---:|
| huge_rank1_2x2 | 1 | 1 | 1 | 1 | 0 |
| huge_rank1_2x3 | 1 | 1 | 1 | 1 | 0 |
| huge_rank1_3x3 | 1 | 1 | 1 | 1 | 0 |
| max_float_rank1_2x2 | 1 | 1 | 1 | 1 | 0 |
| huge_rank3_3x3 | 3 | 3 | 3 | 3 | 0 |
| max_float_rank3_3x3 | 3 | 3 | 3 | 3 | 0 |
| huge_diagonal_rank2 | 2 | 2 | 2 | 2 | 2 |
| subnormal_rank2_3x3 | 2 | 2 | 2 | 2 | 1 |
| subnormal_rank1_2x2 | 1 | 1 | 1 | 1 | 1 |
| subnormal_rank2_2x2 | 2 | 2 | 2 | 2 | 2 |
| subnormal_rank3_3x3 | 3 | 3 | 3 | 3 | 3 |
| mixed_scale_numerical_rank1 | 1 | 1 | 1 | 1 | 1 |

## Error judgment and limits

The acceptance reference is numerical, not experimental, so a physical
error percentage is not applicable.  The predeclared numerical gate is
zero rank mismatches on both execution paths.  The legacy control has
7 targeted errors and 26 fixed-seed scale errors; the repaired
path has zero in both groups.  This establishes boundary behavior of the
rank kernel only.  It does not establish SUBOFF engineering accuracy or
replace independent engineering review.

No figure is included because this is a numerical-kernel regression with
no physical field; the decisive evidence is the per-case rank table and
machine-readable JSON.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1116_37_rank_scale.py \
  --output docs/theme-siteadapt-1230-1116-37/results.json \
  --markdown docs/theme-siteadapt-1230-1116-37/README.md
PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1116_37_rank_scale.py \
  --check docs/theme-siteadapt-1230-1116-37/results.json
```
