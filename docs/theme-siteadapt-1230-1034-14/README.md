# Adversarial audit: extreme-scale no-LAPACK inverse rescaling

## Disposition

**Request changes.**  The submitted fix reproduces its original evidence, but it
has a blocking false-accept path.  The minimal guard in
`candidate_guard.patch.txt` closes the demonstrated false accepts without
regressing the submitted 3 counterexamples or 100-case family.  The guard is
fail-closed: it rejects the 12 new valid matrices instead of inverting them
correctly.  A complete inversion algorithm remains future work.

This is a numerical software audit, not SUBOFF engineering acceptance.  It does
not replace professional review or statutory approval for safety-critical ship
calculations.

## Problem contract

The candidate commit is
`a1c949f60ca64659f28cc8e649cb9e4bce671d32`.  Its stated defect is sequential
division by column and row scales overflowing during the no-LAPACK inverse
fallback, even when the final float64 inverse is representable.  The submitted
fix combines binary exponents with `frexp`/`ldexp`.

The audit asks a different question: can the preceding equilibration lose a
nonzero matrix entry, and can the submitted residual then certify a wrong
inverse because it checks the same lossy balanced matrix?

## Method

1. Execute the candidate `linalg_safe.py` directly from the fixed git object.
2. Reproduce the submitted 3 counterexamples and deterministic 100-case family.
3. Recompute every reference inverse with an independent 80-digit decimal
   Gauss-Jordan elimination on the stored float64 matrix.
4. Add 12 finite 2-by-2 matrices with row dynamic range sufficient to underflow
   `matrix / row_scale` before column equilibration.  Their true inverses are
   representable.
5. Compare the candidate residual with original-space left/right residuals and
   the key nonzero inverse element.
6. Apply a minimal nonzero-loss guard in memory and rerun both the original and
   new families.
7. Mutate 12 predeclared fields in the submitted evidence report and compare
   the submitted validator with a strict source/hash/raw-matrix/recompute gate.

No remote wheel, production solver, or experimental data were used.

## Results

### Original submitted evidence reproduced

| Metric | Predeclared limit | Observed |
|---|---:|---:|
| Legacy counterexample rescaling failures | 3 | 3 |
| Fixed counterexamples accepted | 3 | 3 |
| Fixed family accepted | 100 | 100 |
| Maximum relative Frobenius error | <= 1e-12 | 5.684237806060323e-13 |
| Maximum equilibrated two-sided residual | < 1e-10 | 2.000888343900442e-11 |

### Blocking numerical finding

For every new case, the candidate returns a finite inverse and its own
equilibrated residual is exactly `0.0`.  The independent original-space left
residual is exactly `1.0`, and the key inverse element has relative error
`1.0` because the candidate writes zero where the reference is nonzero.

| Quantity | Candidate result | Independent result |
|---|---:|---:|
| Finite returns | 12/12 | n/a |
| Candidate residual passes | 12/12 | n/a |
| Original-space left residual | not checked | 1.0 in 12/12 |
| Key inverse-element relative error | not checked | 1.0 in 12/12 |
| False accepts | 12/12 | 12/12 |

A representative case is

```text
A = [[2**1023, 2**-1022],
     [2**-1022, 2**-1022]]
```

The first row normalization computes `2**-2045`, which underflows to zero.  The
candidate then inverts a different balanced matrix and its residual accepts
that result.

### Minimal guard proposal

The patch rejects when equilibration maps any original nonzero entry to zero.
It returns an infinite residual in `_residual` and raises in the pure-torch
inverse fallback.

| Guard metric | Observed |
|---|---:|
| Original counterexamples accepted | 3/3 |
| Original family accepted | 100/100 |
| New cases rejected | 12/12 |
| New false accepts | 0/12 |

This is deliberately not described as a complete fix: the new matrices have
representable inverses, but the guard chooses an honest failure over a wrong
answer.

### Evidence-validator finding

The submitted `validate_report` accepts all 12 predeclared mutations.  The
strict validator rejects all 12 and accepts the canonical report.

| Mutation class | Old validator | Strict validator |
|---|---:|---:|
| Source/script hash drift | 2/2 accepted | 2/2 rejected |
| Raw matrix drift | 2/2 accepted | 2/2 rejected |
| Row metric/flag drift | 3/3 accepted | 3/3 rejected |
| Counterexample acceptance drift | 1/1 accepted | 1/1 rejected |
| Threshold/reference drift | 2/2 accepted | 2/2 rejected |
| Summary/root-schema drift | 2/2 accepted | 2/2 rejected |
| **Total** | **12/12 accepted** | **12/12 rejected** |

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme_siteadapt_1230_1034_14_inverse_scale_audit.py \
  --output docs/theme-siteadapt-1230-1034-14/theme-siteadapt-1230-1034-14-results.json \
  --emit-patch docs/theme-siteadapt-1230-1034-14/candidate_guard.patch.txt

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  pytest -q tests/test_theme_siteadapt_1230_1034_14_inverse_scale_audit.py \
  --disable-warnings --maxfail=1
```

## Error judgment

| Quantity | Reference | Observed | Criterion | Answer |
|---|---|---:|---|---|
| Original relative Frobenius error | 80-digit decimal inverse | 5.684237806060323e-13 | <= 1e-12 | yes |
| Original equilibrated residual | candidate balanced space | 2.000888343900442e-11 | < 1e-10 | yes |
| New original-space left residual | stored float64 matrix | 1.0 | must be small | no; 12/12 material failures |
| New key inverse element | 80-digit decimal inverse | relative error 1.0 | must match | no; 12/12 wrong zeros |
| Physical drag/force | none in this audit | n/a | not claimed | not applicable |

The numerical regression references are qualified as independent high-precision
inverses of stored float64 matrices.  They are not experimental SUBOFF data.

## Limitations and next action

- The guard prevents the demonstrated wrong answers but does not recover the
  12 valid inverses.
- A robust follow-up should avoid lossy row normalization or use a pivoting
  method with explicit exponent tracking, then rerun this audit unchanged.
- Remote no-LAPACK wheel behavior, the full repository suite, production
  SUBOFF `C_T`, and independent engineering acceptance were not run.
- The candidate evidence gate should bind source/script hashes, exact raw
  matrices, row metrics, thresholds, reference qualification, and summaries.
