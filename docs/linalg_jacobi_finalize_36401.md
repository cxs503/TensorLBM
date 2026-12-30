# Finalized Jacobi rotation tangent overflow guard

## Scope and decision

This change belongs in TensorLBM because it repairs a solver-local numerical
fallback used by `rank_f64` when LAPACK-backed rank routines are unavailable.
It does not change a public API or a cross-repository contract.

The decision was whether the branch's overflow guard could be ported onto the
current mainline without regressing the newer inverse, rank, real-input, and
tolerance contracts. The alternatives were:

1. keep the historical `tau * tau` expression;
2. replace it unconditionally with a different stable formula;
3. keep the historical arithmetic on the ordinary path and use `hypot` only
   when squaring overflows.

Alternative 3 was selected because it is the smallest change and preserves
bitwise results on ordinary inputs.

## Defect and fix

For large but finite `tau`, the historical expression evaluates `tau * tau` to
infinity. The denominator then becomes infinity, the tangent becomes zero, and
the caller still increments the rotation counter. A sweep can therefore reach
its 50-iteration cap while making no representable progress.

The finalized source adds `_jacobi_rotation_tangent(tau)`:

- ordinary path: `copysign(1, tau) / (abs(tau) + sqrt(1 + tau*tau))`;
- overflow path: denominator uses `math.hypot(1.0, tau)`;
- zero denominator: returns `0.0`.

`_singular_values_f64_pure_torch` now calls the helper and skips a zero tangent
without counting it as a rotation. No public symbol was removed or renamed.

## Three-way port and mainline compatibility

The merge base was `f2d014cd3b2`; the comparison mainline was
`d8eec81a80f`. A three-way merge showed one expected conflict at the tangent
expression. It was resolved by retaining all mainline code and replacing only
that expression with the helper call plus the zero-tangent guard. Before the
final commit the branch was fast-forwarded to `8908160fc0`; `linalg_safe.py` was
byte-identical to the comparison version, so the port required no further
change.

The task listed five mainline behaviors. History inspection showed that all
five were already present in the merge base; mainline additionally added a
strict tolerance contract and formatting/evidence cleanup after the merge base.
Compatibility is as follows:

1. **Pure-torch one-sided Jacobi rank fallback.** The fallback and its threshold
   semantics are unchanged. Only the rotation tangent calculation is guarded.
2. **Singular-matrix inverse rejection.** Candidate residual checks and fallback
   rejection are untouched. A new seam test asserts the established
   `RuntimeError` semantics.
3. **Complex-input rejection.** `_as_f64_matrix` is untouched. New seam tests
   assert `ValueError` for both public helpers.
4. **Scale-equilibrated inverse.** Equilibration, two-sided residual evaluation,
   and Gaussian elimination are untouched; the existing inverse-scale suite
   remains part of the selected comparison.
5. **Concurrent solver formatting cleanup.** Existing mainline formatting was
   preserved. The patch inserts one helper and changes one expression rather
   than reformatting adjacent code.
6. **Strict real tolerance contract.** `_coerce_tolerance` and its validation
   behavior are untouched.

## Imported regression assets

The branch test, benchmark, README, and historical test records were imported.
The active `jacobi_convergence.json` was regenerated against the finalized
source because its validator binds the evidence to the source SHA-256. The
numerical payload is unchanged from the branch record: 2,000 cases, 583 legacy
sweep-cap hits, zero production cap hits, and bitwise-equal old/new singular
values. Only runtime and the source hash changed. The historical `pytest.txt`
and `test_evidence.json` were left unchanged as branch-run records.

## Experimental design

- **Hypothesis:** the overflow guard removes no-op sweep-cap hits without
  changing ordinary-path singular values or mainline validation behavior.
- **Baseline/control:** the historical tangent expression in the imported
  benchmark; origin/main in a separate temporary worktree for full-suite
  comparison.
- **Metrics:** sweep-cap hits, sweeps used, overflow/zero-tangent rotations,
  old/new singular-value difference, rank-mismatch delta, pytest outcomes, and
  a large-condition-number NumPy comparison.
- **Predeclared gates:** zero production cap hits; zero old/new absolute
  difference; no rank-mismatch increase; production/legacy sweep ratio at most
  0.60; zero new full-suite failures relative to mainline.
- **Variables and confounders:** only the tangent expression and zero-tangent
  accounting change. Fixed seeds, identical matrices, single-threaded numerical
  libraries, and the same test command control ordering and environment effects.
- **Repetition rationale:** the imported benchmark uses 500 fixed-seed cases in
  each of four matrix families (2,000 total), sufficient to exercise the
  reproduced overflow regime while remaining deterministic.
- **Analysis:** compare summary counters and bit patterns; parse pytest summaries
  and failure node IDs; require no new failure node IDs relative to mainline.
- **Safety/resource limits:** tests run with bounded worker counts and timeouts;
  no production data or external service is modified.
- **Interpretation limits:** this is numerical-kernel regression evidence, not a
  general SVD accuracy claim or a physical-flow validation.

## Verification

### A. Imported Jacobi convergence suite

Command:

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_theme_siteadapt_1229_2250_81_jacobi_convergence.py
```

Result: **40 passed, 0 failed, 0 skipped**.

### B. Finalized seam suite

Command:

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_linalg_jacobi_finalize_seam.py
```

Result: **9 passed, 0 failed, 0 skipped**. The cases cover huge positive and
negative `tau`, bitwise ordinary-path equivalence, singular inverse rejection,
complex-input rejection, and a condition-number `1e100` matrix whose guarded
singular values match NumPy exactly at the reported precision. After the final
mainline fast-forward, the imported and seam suites were rerun together:
**49 passed, 0 failed**.

### C. Selected linalg/Jacobi/inverse/singular tests

Command:

```bash
PYTHONPATH=src python3 -m pytest -q tests/ -k "linalg or jacobi or inverse or singular"
```

The exact command encountered two pre-existing collection errors in unrelated
application tests and stopped before running the selection.

The broad selection with `--continue-on-collection-errors` was also attempted,
but it did not reach a summary within the 30-minute job limit. To obtain a
controlled comparison, the nine test files whose names match the selected
linalg/Jacobi/inverse scope were run on both the finalized worktree and the
mainline worktree in the same environment:

| side | passed | failed | skipped |
|---|---:|---:|---:|
| finalized worktree | 190 | 7 | 2 |
| mainline worktree | 141 | 7 | 2 |

The seven failure node IDs were identical on both sides; there were **zero new
failures**. The finalized side added exactly 49 passing tests (40 imported plus
9 seam tests). In the local container, the imported convergence, seam, and
real-contract files passed 78/78; the inverse-scale, linalg-safe, and
inverse-residual files had 63 passes and one source-hash evidence failure that
also reproduces on mainline.

The collection errors are reported again in the full-suite comparison below.

### D. Full-suite comparison against origin/main

The requested command was:

```bash
PYTHONPATH=src python -m pytest -q -p no:cacheprovider --continue-on-collection-errors tests/
```

A complete mainline comparison was **not obtained**. Three attempts were made:

1. The exact serial command was stopped after a practical runtime limit; it had
   reached only 3% and had already reported numerous failures.
2. A 32-worker xdist run was rejected by pytest because workers collected
   different test sets (35 collection errors), so its counts were invalid.
3. A 16-way stable file shard run with isolated repository copies was aborted
   after one shard reported a segmentation fault in
   `test_suboff_ad_fp32_gradient.py` and another made no progress.

Because no run produced a complete summary, there are no valid whole-suite
passed/failed/error/skipped counts to report for either side. The controlled
nine-file comparison in section C is the available no-new-failure evidence; it
is not a substitute for the requested full-suite gate.

### Benchmark evidence

The regenerated 2,000-case benchmark reported:

| metric | value |
|---|---:|
| legacy sweep-cap hits | 583 |
| production sweep-cap hits | 0 |
| legacy sweeps | 36,891 |
| production sweeps | 15,498 |
| production/legacy sweep ratio | 0.420102 |
| legacy overflow rotations | 81,177 |
| legacy zero-tangent rotations | 81,177 |
| old/new max absolute difference | 0.0 |
| bitwise-equal cases | 2,000 / 2,000 |
| rank-mismatch delta | 0 |
| legacy/production rank mismatches | 209 / 209 |
| max relative error vs LAPACK (resolved) | 0.050442 |

For the explicit large-condition-number seam case, NumPy and the guarded
fallback both returned `[1e100, 1.0]`; the relative error was **0.0%**, hence
below 3%. For the 2,000-case old/new comparison, the maximum difference was
zero, also below 3%. These gates do not assert general accuracy against LAPACK
at roundoff-scale rank cutoffs.

## Limitations and unresolved items

The requested zero-failure result for the broad selected command was not
achieved. The exact command stops on two unrelated application collection
errors, and the controlled nine-file comparison has seven failures that are
byte-for-byte the same failure node IDs on mainline. These include backend
bitwise-baseline differences, stale source-hash evidence, and a D3Q19 fallback
report failure in the comparison environment. They were not edited or hidden
because the task forbids changing existing tests and evidence.

The full-suite gate is unresolved for the infrastructure reasons listed in
section D. No whole-suite pass/fail comparison is claimed.

The broad 2,000-case benchmark's maximum relative error against LAPACK on
resolved singular values is 0.050442 (5.044%), unchanged between legacy and
production. That metric is not below 3%; the acceptance gates for this fix are
instead zero old/new difference, zero production cap hits, and no rank-mismatch
increase.

No figure is included because this task concerns a scalar numerical-kernel
regression and validation semantics, not a physical field.
