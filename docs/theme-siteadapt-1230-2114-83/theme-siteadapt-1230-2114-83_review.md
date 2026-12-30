# Adversarial review — D3Q27 wheel-smoke extension

## Reviewed artifacts

- `tools/theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py`
- `tests/test_theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py`
- `docs/theme-siteadapt-1230-2114-83/theme-siteadapt-1230-2114-83_evidence.json`
- Evidence SHA-256: `ddf9a0786d7aa5fc83ff575dcef53c4a7250775506af7f57765853bed44a12fa`

## Independence limitations

This is a self-review by the implementation author, not an independent model
review. The execution path, raw JSON, tests, and replay result were inspected,
but no claim of independent reproduction is made. Engineering acceptance and
alternate-wheel qualification remain not_run.

## Scope and checks performed

- Reconstructed the fresh-process control and no-LAPACK worker paths.
- Confirmed the no-LAPACK blocker is installed before TensorLBM import and
  that its probe exercises every patched entry point.
- Confirmed the D3Q27 reference uses an independent velocity/weight table and
  NumPy BGK plus periodic pull streaming.
- Confirmed the production path calls `collide_bgk27` and `stream27_roll`, and
  cross-checks the preallocated `stream27_inplace` path.
- Confirmed mass, momentum, collision mass, moment, equilibrium, reference, and
  in-place-stream gates are enforced at `1e-12`.
- Confirmed the source manifest covers all `src/tensorlbm/**/*.py` files plus
  the four tools used by the suite (1,594 files in the recorded run).
- Ran 43 focused tests, including 30 predeclared report mutations, strict JSON
  ambiguity checks, raw-output hash recomputation, independent reference
  recomputation, and CLI replay accept/reject cases.
- Ran 165 related regression tests across the base wheel smoke, D3Q19 extension,
  no-LAPACK smoke, D3Q27 cumulant smoke, D3Q27 kernels, and safe linear algebra.
- Replayed the canonical evidence with `--check`; both fresh workers matched
  the saved semantic report with zero mismatches.

## Findings

### Medium — confirmed limitation, non-blocking

**No alternate torch wheel was installed or executed.** The no-LAPACK mode is
fault injection, not a binary-wheel qualification. Evidence: the experiment
plan and suite documentation explicitly limit the claim; the worker records
patched-function probes and fallback counters. Remediation: a separate
candidate-wheel job must install/provide the wheel and run the same CLI.

### Medium — confirmed limitation, non-blocking

**D3Q27 has no gather streaming backend in the inspected production module.**
The available paths are `stream27_roll` and the preallocated
`stream27_inplace`; the suite therefore cross-checks those two rather than
claiming a D3Q27 gather comparison. Evidence: `src/tensorlbm/d3q27.py` exports
`stream27`/`stream27_roll`, while `src/tensorlbm/perf_solver.py` provides the
in-place path. Remediation: none for this contract; future gather support
should add a third comparison.

### Low — confirmed limitation, non-blocking

**One deterministic tiny case cannot establish long-run stability,
performance, or physical accuracy.** Evidence: grid `[6, 5, 4]`, one step,
FP64, one thread. Remediation: keep such claims out of this suite and require
separate benchmark/physics validation.

### Resolved during implementation

An initial global-momentum check mistakenly summed per-cell momentum changes
rather than spatial totals; the final code sums spatial axes before computing
the norm. The final evidence reports momentum relative drift
`3.5550146354154626e-16`, and the independent reference test recomputes the
recorded max absolute error exactly.

## Checks not run

- Actual alternate-wheel installation/execution.
- GPU, distributed, multi-node, or long-run execution.
- Full repository test suite.
- SUBOFF physical accuracy or engineering acceptance.
- Independent different-model review.

## Overstated claims

The final report uses "PASS" only for the software smoke contract. It does not
claim physical validation, engineering usability, throughput improvement, or
independent approval.

## Disposition

**Approve with notes for merge as a compatibility smoke extension.** No
blocking correctness or security defect was found in the final worktree.
Independent review and real candidate-wheel execution remain required before
any stronger qualification claim.
