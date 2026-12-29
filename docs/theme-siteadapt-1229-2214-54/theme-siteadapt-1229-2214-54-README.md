# No-LAPACK fault-injection compatibility smoke

**Status: DONE — 10/10 checks pass; 30/30 injected LAPACK entry points are blocked.**

Implementation commit: `2bcff8337da1`. Review status: **pending independent review**.

## 1. Case introduction

A wheel can expose the `torch.linalg` and `numpy.linalg` namespaces while their
LAPACK-backed routines are unavailable.  TensorLBM already has verified
small-matrix fallbacks, but the generic wheel smoke only recorded backend
availability.  This case asks a narrower deployment question: if all public
LAPACK entry points fail before `import tensorlbm`, can the core D2Q9/D3Q19
paths still import and execute correctly?

The fixed numerical cases are an 8 by 8 diagonally dominant inverse, the 19 by
19 D3Q19 MRT matrix, a 16 by 19 by 13 FP64 GEMM, and one 16 by 16 periodic
D2Q9 BGK step at `tau=0.8`.

## 2. Method

1. Spawn fresh `control` and `no_lapack` worker processes with one thread.
2. In the `no_lapack` worker, replace 30 public torch/NumPy LAPACK entry points
   with counted exceptions **before** importing TensorLBM.
3. Probe every replacement once and require the injected exception.
4. Import the public D2Q9 API, run `linalg_safe`, rebuild the D3Q19 MRT matrices,
   run FP64 GEMM against an independent `math.fsum` reference, and advance one
   D2Q9 step against an independent NumPy reference.
5. Compare control and no-LAPACK outputs.  Matrix inverses use relative
   Frobenius difference; GEMM and D2Q9 outputs use canonical FP64 byte hashes.
6. Validate the complete JSON contract, including injection counts, numerical
   gates, comparison consistency, and summary counts.

## 3. Calculated results

| metric | control | no-LAPACK | gate |
|---|---:|---:|---:|
| 8 by 8 inverse max residual | 4.441e-16 | 4.441e-16 | <= 1e-12 |
| D3Q19 MRT two-sided residual | 4.219e-15 | 6.661e-16 | <= 1e-12 |
| FP64 GEMM relative max error | 1.794e-16 | 1.794e-16 | <= 1e-12 |
| D2Q9 mass relative drift | 2.223e-16 | 2.223e-16 | <= 1e-12 |
| D2Q9 reference max abs error | 0.000e+00 | 0.000e+00 | <= 1e-12 |

The no-LAPACK worker recorded 30/30 successful injection probes.  During the
real checks it blocked `torch.linalg.inv`, `torch.linalg.matrix_rank`, and
`numpy.linalg.inv` four times each, proving that the fallback paths were
actually exercised.

Control/no-LAPACK comparison:

| comparison | value | gate |
|---|---:|---:|
| 8 by 8 inverse relative difference | 8.592e-17 | <= 1e-12 |
| D3Q19 inverse relative difference | 2.318e-16 | <= 1e-12 |
| GEMM bitwise equal | True | True |
| D2Q9 step bitwise equal | True | True |

### Root cause found and fixed

The first no-LAPACK run failed at import: `tensorlbm.solver` called
`numpy.linalg.inv` at module import to build the D2Q9 MRT inverse.  The legacy
call now reproduces as `LapackDisabled` under injection.  The
localized fix routes that inverse through `tensorlbm.linalg_safe.inverse_f64`;
the fixed two-sided residual is 3.331e-16.

## 4. Figures

No field plot is included because this is a software-compatibility and backend
failure-injection task, not a physical flow simulation.  The relevant evidence
is the numerical table, raw JSON report, and test output.

## 5. Notes and limitations

- This is fault-injection evidence, **not** a real no-LAPACK wheel installation.
- Only the current CPU interpreter was exercised; no package was installed or
  downloaded.
- GPU, distributed execution, long-run stability, and throughput are outside
  this contract.
- The strict validator accepts coherent honest-failure reports but rejects
  relaxed thresholds, missing injection evidence, non-finite metrics, check
  reordering, illegal skips, hash drift, and summary drift.

## 6. Error judgment

All key numerical errors are at or below `1e-12`, therefore all are **<3%**.
The control/no-LAPACK matrix differences are also below `1e-12`, and the GEMM
and D2Q9 step outputs are bitwise identical.  The predeclared acceptance gates
pass.

## Test evidence

- New suite: 35 passed, 0 failed, 0 skipped.
- Related solver/linalg/wheel tests: 72 passed, 0 failed, 0 skipped.
- Public lazy-export tests: 10 passed, 0 failed, 0 skipped.

Raw evidence:

- `theme-siteadapt-1229-2214-54-results.json`
- `theme-siteadapt-1229-2214-54-root-cause.json`
- `theme-siteadapt-1229-2214-54-summary.json`
- `theme-siteadapt-1229-2214-54-pytest.txt`
- `theme-siteadapt-1229-2214-54-related-pytest.txt`
- `theme-siteadapt-1229-2214-54-public-api-pytest.txt`

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python tools/theme_siteadapt_1229_2214_54_no_lapack_smoke.py --threads 1 \
  --output no-lapack-smoke.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/test_theme_siteadapt_1229_2214_54_no_lapack_smoke.py
```
