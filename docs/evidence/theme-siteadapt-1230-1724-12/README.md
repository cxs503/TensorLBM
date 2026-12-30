# T07 residual adversarial audit of mixed-precision stability evidence

**Status:** implementation complete, pending independent verification.
**Engineering acceptance:** `not_evaluated_pending_independent_verification`.

## Problem and scope

The audited generator `theme-siteadapt-1230-1438-31` records four routes on two
periodic shear-wave cases and checks source hashes, raw-history shape, summary
recomputation and observations. It does **not** rebuild the trajectories from
the initial state. Therefore a bundle whose raw histories, summaries and
observations are changed together can remain internally consistent while no
longer representing the declared computation.

This audit asks whether that residual gap is exploitable. It also probes
boolean/integer/float type confusion and forged runtime identity. The scope is
evidence integrity for the small T07 stability measurement; it is not a SUBOFF
force-coefficient validation.

## Method

1. Pin the audited generator, its five source files and the canonical evidence
   artifact with SHA-256 constants.
2. Regenerate the baseline bundle from the current source without modifying the
   archived artifact.
3. Rebuild both cases from their initial states: D2Q9 `32 x 32`, 500 steps and
   D3Q19 `16 x 16 x 16`, 300 steps, four routes per case.
4. Compare the complete submitted bundle against the recomputation. Integers,
   booleans, strings, object keys and list lengths are type-strict; floating
   point values must agree bit-for-bit after the JSON round trip.
5. Apply 17 predeclared single-concept residual mutations. For each mutation,
   record whether the original gate accepts it and whether the strict auditor
   rejects it.

The archived bundle from the earlier task is stale against the current
`gemm_collision.py`: its recorded source hash is
`5e83df66e9f5c0b629b7cc455018f80ac35b62385d4827ead259f2679e39c32c`, while the
current pinned hash is
`f8f0ffb4f2076f4808b09bc29a522de019324ca566dc1a8dc393d8ad5e7101ab`.
The archived file was left unchanged; `recomputed_baseline.json` is the fresh
bundle used by this audit.

## Mutation results

| mutation class | count | original gate accepted | strict gate rejected |
|---|---:|---:|---:|
| schema version boolean/float | 2 | 2 | 2 |
| step boolean | 1 | 1 | 1 |
| case step count float | 1 | 1 | 1 |
| shape floats | 1 | 1 | 1 |
| forged Python/torch version | 2 | 2 | 2 |
| forged thread count | 1 | 1 | 1 |
| false finiteness with refreshed summary | 1 | 1 | 1 |
| coordinated mass/energy/amplitude/error/momentum edits | 5 | 5 | 5 |
| swapped BF16 route histories | 1 | 1 | 1 |
| zeroed FP64 reference history | 1 | 1 | 1 |
| **total** | **17** | **17** | **17** |

Strict-gate crashes: **0**. The canonical fresh bundle passes `--check` with
exit code 0.

## Measured numerical context

These values are copied programmatically from `results.json` and the fresh
bundle; they are not engineering acceptance criteria.

| quantity | D2Q9 | D3Q19 | interpretation |
|---|---:|---:|---|
| conservative max same-input operator error | 9.064173e-4 | 9.064580e-4 | below the predeclared 2e-2 numerical bound |
| conservative relative mass drift | 8.847565e-9 | 8.847565e-9 | below the predeclared 1e-6 bound |
| conservative amplitude vs FP32 GEMM | 1.254829e-4 | 5.299099e-4 | relative difference |
| conservative amplitude vs analytic | 6.011278e-3 | 4.577423e-2 | coarse-grid dispersion remains visible in D3Q19 |
| plain BF16 amplitude / analytic | 6.897885 | 97.959582 | preserved negative result |

Explicit `<3%` answers, with reference qualification:

- Conservative same-input operator error vs the FP64 **numerical** reference:
  **yes**, 0.0905% at worst.
- Conservative amplitude vs analytic shear decay: D2Q9 **yes** (0.601%);
  D3Q19 **no** (4.577%). The D3Q19 result is not hidden or relaxed.
- Conservative amplitude vs the FP32 GEMM **numerical** route: **yes** for both
  cases (0.0125% and 0.0530%).
- Plain BF16 amplitude vs analytic: **no** for both cases (589.8% and 9695.96%
  relative error); this is the expected negative result.

No experimental reference is used, so these answers do not constitute a `<3%`
engineering-accuracy claim.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1724-12_t07_residual_audit.py \
  --check docs/evidence/theme-siteadapt-1230-1724-12/recomputed_baseline.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1724-12_t07_residual_audit.py \
  --out docs/evidence/theme-siteadapt-1230-1724-12/results.json \
  --mutation-report docs/evidence/theme-siteadapt-1230-1724-12/mutation_report.json
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme-siteadapt-1230-1724-12_t07_residual_audit.py
```

## Test evidence

- New residual-audit suite: **43 passed**, 1 third-party deprecation warning.
- Related mixed-precision suites excluding the stale archived bundle:
  **12 passed**, 1 warning.
- The earlier evidence suite was also run unchanged: **63 passed, 3 failed**.
  All three failures are the same pre-existing stale-source-hash issue in the
  archived bundle; no existing test or archived artifact was modified.
- `python -O --check` on the fresh bundle: exit code 0.
- All new repository files pass the strict site-information scan with `[]`.

## Limitations and safety

- The measurement has periodic boundaries, no walls, no turbulence and no
  SUBOFF force observable.
- FP64 and FP32 GEMM routes are numerical references, not experiments.
- The strict auditor intentionally requires the pinned source and runtime
  reproduction; a legitimate source change requires a new audit bundle.
- No remote compute or accelerator execution was performed.
- Independent verification has not been performed. This evidence does not
  replace professional review or sign-off for ship safety.
