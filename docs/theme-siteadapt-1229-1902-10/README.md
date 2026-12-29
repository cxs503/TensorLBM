# No-LAPACK rank fallback: singular-value semantics

## Decision and hypothesis

The no-LAPACK rank path must agree with `torch.linalg.matrix_rank` on the same
float64 matrix. The pre-fix Gaussian-elimination fallback used elimination
pivots and `max(abs(matrix))` as its scale, which is not the singular-value
threshold used by the reference path. The hypothesis was that this semantic
difference causes reproducible rank misclassification on row/column-scaled,
rank-deficient, and non-square matrices.

## Controlled comparison

- Control: the pre-fix elimination-pivot implementation, reproduced in the benchmark.
- Treatment: the one-sided Jacobi singular-value fallback.
- Reference: `torch.linalg.matrix_rank` and `torch.linalg.svdvals` on float64 CPU tensors.
- Random family: 1000 fixed-seed matrices, dimensions 1..12,
  random rank deficiency, and row/column scales in [1e-12, 1000000000000.0].
- Targeted family: 10 fixed-seed larger matrices selected because
  the control disagrees with the reference.
- Singular-value accuracy family: 200 fixed-seed well-conditioned
  matrices, dimensions 1..19.
- Predeclared gates: zero treatment rank mismatches and maximum singular-value
  relative error <= 1e-12.

## Results

| Family | Control matches | Treatment matches | Total |
|---|---:|---:|---:|
| Random scaled/rank-deficient | 853 | 1000 | 1000 |
| Targeted regression | 0 | 10 | 10 |

The treatment maximum singular-value relative error on the well-conditioned
family was 3.959e-15, below the
1e-12 gate. Overall result: `True`.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme_siteadapt_1229_1902_10_rank_fallback.py \
  --output docs/theme-siteadapt-1229-1902-10/rank_fallback_results.json
PYTHONPATH=src pytest -q \
  tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py \
  tests/test_theme_siteadapt_1229_1902_10_rank_fallback.py
```

## Limitations

The singular-value accuracy gate is evaluated on well-conditioned matrices.
For extremely ill-conditioned matrices, the acceptance decision is rank
agreement at the reference tolerance, not relative accuracy of singular values
that are numerically indistinguishable from zero. The Jacobi sweep cap is 50;
the fixed families above pass within that cap. No performance claim is made.
