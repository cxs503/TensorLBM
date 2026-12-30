# Adversarial audit: no-LAPACK smoke evidence gates

## Disposition

**Request changes.**  Both subject suites execute successfully and their
canonical reports pass the existing validators.  However, all 12 predeclared
semantic mutations are also accepted by those validators.  The strict gate in
`tools/theme_siteadapt_1230_1110_34_no_lapack_evidence_audit.py` accepts both
canonical reports and rejects all 12 mutations.

This is a numerical software evidence audit.  It does not modify the production
solvers, does not test a real wheel without LAPACK, and does not claim SUBOFF
engineering acceptance.

## 1. Case introduction

The two subject suites are compatibility gates for CPU wheel environments where
public LAPACK entry points may be absent:

| Suite | Numerical coverage | Deterministic workload |
|---|---|---|
| Base no-LAPACK smoke | import, 8x8 inverse/rank, D3Q19 19x19 MRT, FP64 GEMM, D2Q9 step | GEMM 16x19 by 19x13; D2Q9 grid 16x16; tau=0.8 |
| D3Q27 cumulant no-LAPACK smoke | import, D3Q27 27x27 MRT, cumulant 27x27 moment matrix, collision | grid 2x3x4; tau=0.8 |

Both suites use a predeclared numerical tolerance of `1e-12`.  The engineering
motivation is to prevent a tampered or internally inconsistent compatibility
report from falsely releasing a no-LAPACK environment into the SUBOFF production
chain.

## 2. Method

1. Execute both subject suites for real in fresh worker processes.
2. Accept the canonical reports only after the existing validator and the new
   strict validator both pass.
3. Apply 12 predeclared mutations that preserve the existing validator's local
   consistency while breaking one of the following bindings:
   - inverse array values to two-sided residuals and independent inverses;
   - output arrays to SHA-256 hashes;
   - reported residual/error/extremum metrics to recomputed values;
   - comparison derivatives to the stored control/no-LAPACK arrays;
   - matrix hashes to the deterministic D3Q27 matrix.
4. Recompute D3Q19/D3Q27 residuals and ranks with independent NumPy LAPACK
   references, recompute array hashes, replay GEMM/D2Q9/cumulant collision
   outputs, and recompute all comparison derivatives.
5. Record the old and strict validator disposition for every mutation in
   `theme-siteadapt-1230-1110-34-results.json`.

The strict gate is deliberately fail-closed.  It requires exact metric field
sets, exact runtime-call labels, hash/value agreement, recomputed residuals,
and recomputed comparison dictionaries.

## 3. Results

### Canonical numerical evidence

| Quantity | Control | No-LAPACK | Limit |
|---|---:|---:|---:|
| Base 8x8 inverse residual | 4.440892098500626e-16 | 4.440892098500626e-16 | <= 1e-12 |
| Base D3Q19 MRT residual | 4.218847493575595e-15 | 2.1316282072803006e-14 | <= 1e-12 |
| Base GEMM relative max error | 1.7935364305017586e-16 | 1.7935364305017586e-16 | <= 1e-12 |
| Base D2Q9 mass drift | 2.2231039485792604e-16 | 2.2231039485792604e-16 | <= 1e-12 |
| Cumulant D3Q27 MRT residual | 4.769587956200137e-15 | 4.769587956200137e-15 | <= 1e-12 |
| Cumulant moment residual | 1.9984014443252818e-15 | 0.0 | <= 1e-12 |
| Cumulant collision mass drift | 4.3533422448485134e-16 | 4.3533422448485134e-16 | <= 1e-12 |
| Cumulant collision momentum drift | 4.391253759182121e-15 | 4.729042509888438e-15 | <= 1e-12 |

The base control/no-LAPACK comparison has maximum inverse difference
`4.210394362043553e-16`; the cumulant comparison has maximum output difference
`5.396380852463126e-16`.  Both are below `1e-12`.

### Mutation matrix

| Mutation | Existing validator | Strict gate | Strict rejection evidence |
|---|---:|---:|---|
| Base 8x8 inverse value drift | accepted | rejected | residual recomputed as 0.5025000000000002 |
| Base D3Q19 inverse value drift | accepted | rejected | residual recomputed as 7.500000000000012 |
| Base GEMM output hash drift | accepted | rejected | hash differs from replayed GEMM |
| Base D2Q9 output hash drift | accepted | rejected | hash differs from replayed D2Q9 step |
| Base 8x8 residual metric drift | accepted | rejected | reported 5e-13, recomputed 4.440892098500626e-16 |
| Base D3Q19 residual metric drift | accepted | rejected | reported 0.0, recomputed 4.218847493575595e-15 |
| Base GEMM error metric drift | accepted | rejected | reported 0.0, recomputed 1.3322676295501878e-15 |
| Base D2Q9 minimum-population drift | accepted | rejected | reported 0.27355551282146606, recomputed 0.02355551282146607 |
| Cumulant inverse value drift | accepted | rejected | stored inverse hash mismatch |
| Cumulant collision value drift | accepted | rejected | stored output hash mismatch |
| Cumulant comparison metric drift | accepted | rejected | stored output hash and recomputed comparison mismatch |
| Cumulant matrix hash drift | accepted | rejected | deterministic D3Q27 matrix hash mismatch |
| **Total** | **12/12 false accepts** | **12/12 rejected** | **0 strict false accepts** |

## 4. Figures

No field cloud or physical comparison curve is produced.  This task audits
machine-readable evidence integrity rather than a physical flow field; the
primary evidence is the JSON mutation matrix and the reproducible numerical
tables above.  Adding a decorative plot would not strengthen the acceptance
criterion.

## 5. Notes and limitations

- The existing validators are internally coherent but do not fully bind every
  reported array, hash, metric, and comparison derivative.  They should not be
  used alone as tamper-evident evidence gates.
- The strict gate reuses production collision functions for output replay while
  independently checking hashes, residuals, ranks, and derivatives.  It is not
  a fully independent solver implementation.
- The no-LAPACK collision output is not bitwise equal to the control output; the
  strict gate therefore checks its stored hash, recomputes conservation from
  the stored values, and enforces the predeclared relative comparison limit.
- No real no-LAPACK wheel, remote CPU job, production SUBOFF `C_T` run, full
  repository suite, or independent engineering acceptance was performed.
- The audit proposes stricter evidence validation; it does not silently patch
  the subject validators or alter existing tests.

### Test evidence

- New audit regression suite: `35 passed, 1 warning`.
- Existing subject suites: `51 passed, 1 warning`.
- One-key evidence recheck: `status=PASS`, `old_false_accepts=12`,
  `strict_rejections=12`, `strict_false_accepts=0`.

## 6. Error judgment

| Quantity | Reference | Observed | Criterion | Answer |
|---|---|---:|---:|---|
| Canonical matrix residuals | deterministic stored float64 matrices | <= 2.1316282072803006e-14 | <= 1e-12 | yes |
| Canonical array hashes | replayed deterministic outputs | exact match | exact | yes |
| Semantic mutations | predeclared binding contract | 12/12 old false accepts | must be rejected | no for old gate |
| Strict semantic mutations | same contract | 12/12 rejected | 12/12 | yes |
| Physical drag/force error | none | n/a | experimental/reference baseline required | not applicable |

**Is the physical error <3%?**  Not applicable: this audit has no experimental or
literature baseline and makes no physical `C_T` accuracy claim.  The relevant
software criterion is exact evidence binding plus the predeclared `1e-12`
numerical tolerance; no threshold was relaxed.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme_siteadapt_1230_1110_34_no_lapack_evidence_audit.py \
  --output docs/theme-siteadapt-1230-1110-34/theme-siteadapt-1230-1110-34-results.json \
  --base-output docs/theme-siteadapt-1230-1110-34/theme-siteadapt-1230-1110-34-base-report.json \
  --cumulant-output docs/theme-siteadapt-1230-1110-34/theme-siteadapt-1230-1110-34-cumulant-report.json \
  --verdict docs/theme-siteadapt-1230-1110-34/verdict.json

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme_siteadapt_1230_1110_34_no_lapack_evidence_audit.py \
  --check \
  --output docs/theme-siteadapt-1230-1110-34/theme-siteadapt-1230-1110-34-results.json \
  --verdict docs/theme-siteadapt-1230-1110-34/verdict.json

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  pytest -q tests/test_theme_siteadapt_1230_1110_34_no_lapack_evidence_audit.py \
  --disable-warnings --maxfail=1
```

## Remediation

Integrate the strict checks into the subject validators or require this audit
gate before accepting no-LAPACK smoke artifacts.  At minimum, bind array values
to hashes, recompute residuals and comparison derivatives, require exact metric
and runtime-call field sets, and record subject source hashes with every report.
