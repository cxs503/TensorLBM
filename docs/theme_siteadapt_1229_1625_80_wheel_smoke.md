# Generic torch wheel compatibility smoke suite

## Purpose and scope

This tool answers a narrow deployment question: can a candidate Python/torch
environment import TensorLBM, execute verified small-matrix linear algebra,
perform a deterministic FP64 GEMM, and advance one periodic D2Q9 BGK step? It
does not install a wheel, download dependencies, benchmark throughput, or
claim physical validation.

The implementation commit bound to this evidence is
`7e4121781cce`.

## Contract

The JSON report has schema version `1.0` and exactly four
ordered checks:

1. `import`: import numpy, torch, and TensorLBM; require the public
   `equilibrium`, `macroscopic`, `collide_bgk`, and `stream` symbols.
2. `linalg`: invert a deterministic 8 by 8 diagonally dominant matrix through
   `tensorlbm.linalg_safe`; require full rank and max-norm inverse residual at
   most `1e-12`.
3. `gemm`: multiply deterministic 16 by 19 and 19 by 13 FP64 matrices; compare
   with an independent scalar-loop `math.fsum` reference; require max relative
   error at most `1e-12`.
4. `single_step`: advance a 16 by 16 periodic D2Q9 field for one BGK step with
   `tau=0.8`; require finite positive populations, mass relative drift at most
   `1e-12`, and max absolute difference from an independent NumPy reference at
   most `1e-12`.

A check exception becomes a `FAIL` row with a one-line path-redacted error. If
`import` fails, dependent checks are `SKIP` rather than being reported as
passed. The process exits 0 only when all four checks pass.

## Reproduction

```bash
PYTHONPATH=src python tools/theme_siteadapt_1229_1625_80_wheel_smoke.py \
  --output wheel-smoke.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/test_theme_siteadapt_1229_1625_80_wheel_smoke.py
```

The CLI prints the same JSON that it writes with `--output`. The default smoke
thread count is one; `--threads` must be positive.

## Measured result

Environment: Python 3.11.6, torch 2.7.1, numpy
2.4.6, TensorLBM 0.3.0.

| check | status | duration_s | key metrics |
|---|---|---:|---|
| import | PASS | 4.257289 | public_api_ok=True; threads=1 |
| linalg | PASS | 0.003775 | rank=8/8; inverse_residual_max=4.4408920985006262e-16 |
| gemm | PASS | 0.001330 | relative_max_error=1.7935364305017586e-16; absolute_max_error=1.3322676295501878e-15 |
| single_step | PASS | 0.002570 | mass_relative_drift=2.2231039485792604e-16; reference_max_abs_error=0 |

Overall: **PASS**, with
4/4 passed,
0 failed, and 0 skipped.
The targeted pytest run exited 0 with
17 passed, 0 failed,
0 skipped, and 1 warning in
7.82 s.

Raw machine-readable evidence:

- `docs/theme_siteadapt_1229_1625_80_wheel_smoke_evidence.json`
- `docs/theme_siteadapt_1229_1625_80_wheel_smoke_test_evidence.json`

## Failure-path coverage

The tests assert invariants and rejection behavior, not only successful code
execution. They cover summary-count drift, non-finite metrics, missing checks,
a numerically invalid `PASS`, an illegal `SKIP`, environment-field drift,
check exceptions, non-finite check output, import-failure propagation, path
redaction, CLI JSON identity, and invalid thread counts.

## Limitations

- Only the current CPU interpreter was exercised; no alternate torch wheel was
  installed or downloaded.
- GPU execution, distributed execution, long-run stability, and performance
  scaling are outside this smoke contract.
- The linalg check records whether torch and numpy LAPACK backends respond, but
  this run does not constitute a separate no-LAPACK wheel qualification.
- Passing these checks establishes software compatibility for the tested paths,
  not scientific or engineering validity of a flow result.
