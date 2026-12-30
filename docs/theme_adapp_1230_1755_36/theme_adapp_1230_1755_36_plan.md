# T13 residual regression-binding audit plan

## Decision and alternatives

The T13 MRT/cumulant microbenchmark emits a `regression` block that is used as
performance evidence for the SUBOFF GEMM path. Two alternatives were considered:

1. trust the existing report validator because every regression row is internally
   self-consistent;
2. independently recompute the regression block from the candidate and baseline
   reports, pin the declared threshold, and bind the archived artifact hashes.

The second alternative is required because internal consistency does not prove
that a row came from the supplied baseline or candidate timings.

## Hypothesis and predeclared outcome

The existing `strict_validate` gate accepts all 16 predeclared regression-binding
mutations. A cumulative gate that recomputes all 24 workload/phase rows from raw
report medians and checks canonical artifact hashes rejects all 16 while
accepting the canonical archived pair and six legitimate controls.

## Scope and method

- Reviewed artifacts: the archived T13 MRT/cumulant candidate report and its
  baseline report.
- Reconstruct compatibility, baseline hash, threshold, row order, medians,
  ratios, pass flags, and summary binding without calling the original
  `compare_to_baseline` implementation.
- Keep the existing derivative/timing strict gate as a prerequisite.
- Supplementary diagnostic: also run the cumulative gate with only the baseline hash pinned and report how many mutations are rejected. This distinguishes source-binding failures from candidate-identity failures and has no separate acceptance threshold.
- Pin the archived candidate and baseline canonical SHA-256 values for the audit;
  keep them optional for reusable CI validation of fresh reports.

## Mutation classes

1. drop the regression block;
2. forge the baseline hash;
3. forge a baseline median;
4. forge a candidate median;
5. swap baseline and candidate medians;
6. inflate the declared regression threshold;
7. declare a false incompatibility;
8. reorder regression rows;
9. substitute a different valid baseline;
10. coordinate baseline timing tampering with a refreshed regression block;
11. coordinate candidate timing tampering with a refreshed regression block;
12. forge the candidate source commit;
13. forge the baseline source commit and refresh its hash;
14. forge the baseline environment and refresh the regression block;
15. forge the candidate environment and refresh the regression block;
16. forge the candidate configuration and refresh the regression block.

## Legitimate controls

- canonical archived pair with both hashes pinned;
- canonical JSON round trip with both hashes pinned;
- candidate identical to its baseline;
- honest 2x candidate slowdown with a failed performance gate;
- honest environment incompatibility with a failed performance gate;
- semantically identical JSON with reordered object keys.

## Acceptance and stopping rule

- Old strict gate false accepts: 16/16.
- New binding gate rejections: 16/16.
- Canonical and legitimate controls accepted: 7/7 including the canonical case.
- At least 30 tests pass.
- One-command `--check` returns zero.
- No remote compute is used.

If any predeclared mutation is rejected by the old gate or accepted by the new
gate, record the discrepancy and stop rather than reclassifying the mutation.

## Limits

This audit establishes evidence-binding integrity, not physical accuracy or
engineering acceptance. It does not rerun production-size SUBOFF grids and does
not replace independent model-family verification.
