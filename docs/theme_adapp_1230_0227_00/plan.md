# Predeclared audit plan — theme_adapp_1230_0227_00

## Decision and alternatives

Decision: determine whether the archived T05 mixed-VJP result is reproducible,
behaviorally comparable, and safe to cite as evidence for differentiable
SUBOFF optimization cost.

Alternatives:

1. accept the archived 8.09% reduction as a like-for-like wrapper-overhead result;
2. treat it as a historical measurement of a non-equivalent benchmark and require
   a strict, reproducible evidence contract before reuse.

## Hypotheses

- H1: all archived summary statistics and gate-derived values can be recomputed
  from the 21 raw repeat records within relative tolerance `1e-12`.
- H2: the benchmark's `legacy_mixed_fp32` is not behaviorally equivalent to the
  actual pre-optimization implementation: it permits double backward while the
  old `@once_differentiable` implementation rejects it.
- H3: the 8.09% result cannot be attributed solely to Python wrapper overhead
  without an ablation, because the optimized path also changes the CPU product
  layout to `linear`.
- H4: the existing report generator accepts materially inconsistent evidence and
  can print a passing claim even when the recorded gate fails.

## Metrics and controls

- Primary integrity metric: maximum relative difference between archived and
  recomputed summary/gate values; acceptance `<= 1e-12`.
- Behavioral metric: double-backward supported flag for the exact old reference,
  benchmark legacy, and current production wrapper.
- Performance metric: same-process, same-input, one-thread total wall time for
  cumulative ablations and the current wrapper; seven repeats with rotating
  deterministic order. Report medians and paired repeat ratios; do not tune a
  threshold after observing results.
- Mutation metric: number of predeclared corrupted bundles for which the old
  report generator returns zero and the strict gate returns nonzero.

## Fixed workload and environment record

- Shape: left `4 x 19`, right `19 x 4096`, FP64.
- Seed: `1651`; one CPU thread; autocast disabled.
- Archived workload: 30 warmups, 7 repeats, 1500 iterations per repeat.
- Fresh workload: same defaults unless resource limits require fewer iterations;
  any deviation is recorded in the result JSON.
- Ablation workload: 30 warmups, 7 repeats, 500 iterations per repeat.

## Predeclared mutations

1. drift `gate.observed_reduction` without changing raw samples;
2. set `gate.performance_pass=false` while leaving `gate.pass=true`;
3. set parity false while leaving `gate.parity_pass=true`;
4. remove one raw sample from every metric of one scope;
5. drift one median without changing its samples;
6. drift one total sample away from `forward + backward`;
7. replace one timing sample with a non-finite value;
8. replace one timing sample with a negative value;
9. invert one scope's minimum and maximum;
10. set the smoke gradient relative error to `0.2` while retaining the report's
    `<3%` sentence;
11. set `gate.pass=false` while retaining the report's passing sentence.

The old report generator is considered a false accept when it exits zero and
emits the relevant claim. The strict gate must reject all 11 mutations.

## Analysis and stopping rule

- Recompute medians, minima, maxima, sample counts, total identities, reduction,
  ratios, and all boolean gate fields from raw data.
- Use exact equality for counts and booleans; relative tolerance `1e-12` for
  derived floating-point values; require finite positive timings.
- Stop after one complete audit pass. If the fresh benchmark does not reproduce
  the historical reduction, report the observed value without changing the
  predeclared 5% gate.
- No remote or accelerator execution is required. No physical-error claim is
  made because this is a software performance audit, not a flow validation.

## Safety and scope

Only new files prefixed with `theme_adapp_1230_0227_00` are added. Existing
numerical kernels, tests, and assertions are not modified. All evidence remains
within the repository size and information-disclosure limits.
