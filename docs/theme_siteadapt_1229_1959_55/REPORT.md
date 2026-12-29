# Small-K direct-output contract hardening

## 1. Case introduction

`small_k_mm_out(A, X, out)` is the preallocated-output CPU entry point for the
small-K GEMM kernel. Its documented contract is to return `False` when a call
is unsupported so callers can fall back. The audit targeted FP32 and FP64
4×4 by 4×4, 4×4 by 4×3, shifted overlapping views, a non-tensor output, and a
non-contiguous output. Legal controls were 4×4×4 and 19×19×64 products.

The physical setting is a numerical kernel rather than a flow field; no mesh,
fluid parameter, or experimental reference value applies.

## 2. Method

The experiment was preregistered in
`docs/theme_siteadapt_1229_1959_55_prereg.md`. A deterministic seed of
1959 generated every input. The before arm ran at commit
`1e4bde7c5085cfae9b5453748852e7c157fc74ff`; the fixed arm ran at commit
`cac5d2ae7a66f129f038a10e0e556fb3b49723e7`. Both arms executed the real kernel. The library
loader was wrapped only to count dispatch-boundary calls; no numerical result
was substituted.

The before gate required all four exact-alias cases to mutate an input and
exceed `1e-3` maximum absolute error, and both non-tensor cases to raise
`AttributeError`. The fixed gate required all 12 invalid cases to return
`False`, preserve both inputs bitwise, and make zero library lookups. Four
legal controls had to remain bitwise equal to `torch.mm`.

The fix adds only local validation before library lookup: `out` must be a
strided tensor and must not share storage with either input. Same-storage
views are rejected conservatively, including shifted overlaps.

## 3. Results

### Before: confirmed silent corruption

| dtype | case | max absolute error | mutated input |
|---|---|---:|---|
| torch.float32 | out_equals_a | 6.434651e+00 | A |
| torch.float32 | out_equals_x | 4.178745e+00 | X |
| torch.float64 | out_equals_a | 1.397833e+01 | A |
| torch.float64 | out_equals_x | 2.838858e+00 | X |

All 4/4 exact-alias cases returned
`True` with wrong output. Both non-tensor cases raised
`2/2` observed
`AttributeError` exceptions. Shifted overlapping views were also corrupted:

| dtype | case | max absolute error |
|---|---|---:|
| torch.float32 | overlap_a_view | 1.297367e+01 |
| torch.float32 | overlap_x_view | 1.910895e+01 |
| torch.float64 | overlap_a_view | 2.249087e+00 |
| torch.float64 | overlap_x_view | 6.375527e+00 |

### After: fail-closed contract

- Invalid cases returned `False`, preserved both inputs, and made zero library
  lookups: 12/12.
- Legal controls remained bitwise equal to `torch.mm`:
  4/4.

| dtype | shape | max absolute error | bitwise equal |
|---|---|---:|---|
| torch.float32 | 4×4×4 | 0.000000e+00 | True |
| torch.float32 | 19×19×64 | 0.000000e+00 | True |
| torch.float64 | 4×4×4 | 0.000000e+00 | True |
| torch.float64 | 19×19×64 | 0.000000e+00 | True |

### Test evidence

| suite | passed | failed | errors | skipped | wall s |
|---|---:|---:|---:|---:|---:|
| new contract tests | 18 | 0 | 0 | 0 | 4.307 |
| small-K and route regressions | 203 | 0 | 0 | 0 | 26.115 |

Commands, both exit code 0:

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_theme_siteadapt_1229_1959_55_out_contract.py --junitxml=/tmp/theme_siteadapt_1229_1959_55_new.xml
PYTHONPATH=src python3 -m pytest -q tests/test_small_k_gemm.py tests/test_theme_siteadapt_1229_1732_29_smallk_dispatch.py tests/test_theme_siteadapt_1229_1722_25_suboff_gemm_route.py --junitxml=/tmp/theme_siteadapt_1229_1959_55_regression.xml
```

Raw summaries are `pytest_new.json` and `pytest_regression.json`; before/after
raw observations are `before.json` and `after.json`.

## 4. Figure policy

No field cloud map or flow curve is emitted because this is a linear-algebra
output-contract task, not a flow simulation. The per-case error and mutation
tables plus machine-readable JSON represent the complete numerical evidence;
a flow figure would be misleading.

## 5. Notes and limitations

- The confirmed defect was blocking: the function returned success while
  silently corrupting inputs and results.
- The storage check is conservative. It may reject disjoint views of the same
  storage; callers can pass a fresh output buffer instead.
- External aliases that PyTorch cannot observe are outside this test scope.
- No throughput or remote-resource claim is made.
- This is an executor self-review, not an independent review. Independent
  reproduction remains pending.

## 6. Error judgment and disposition

Before the fix, the four exact-alias errors were 6.434651e+00, 4.178745e+00, 1.397833e+01, 2.838858e+00,
all above the predeclared `1e-3` reproduction threshold. After the fix, the
invalid escape count is 0/12 and the legal-control maximum absolute error is
0.000000e+00.

Explicit answer to “是否 <3%”: **not applicable as a physical accuracy
question** because there is no physical reference. For the legal numerical
controls, the observed error is 0%, therefore below 3%.

Disposition: **request changes before the fix; approve with notes after the
fix, pending independent review**.
