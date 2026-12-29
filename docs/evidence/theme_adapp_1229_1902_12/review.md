# theme-adapp-1229-1902-12: adversarial review

## Reviewed artifacts

- source change in `src/tensorlbm/gemm_step.py`;
- audit tool `tools/theme_adapp_1229_1902_12_rate_domain.py`;
- contract tests `tests/test_theme_adapp_1229_1902_12_rate_domain.py`;
- raw before/after evidence and sanitized validation summary in this directory.

## Independence limitation

This review was performed by the same executor who authored the change. Repeating the audit in a
separate execution environment checks reproducibility, but it is not an independent human or model
review. The disposition below therefore remains subject to independent review.

## Scope and checks performed

- reconstructed the public call path: `differentiable_step_gemm` -> `_collision_rates` -> selected
  MRT/cumulant collision;
- enumerated all seven exposed rate keys and six invalid classes (`42` cases);
- checked Python floats and scalar tensors, including non-real types;
- checked all seven keys at three legal values (`21` AD/FD cases);
- ran the new tests together with selected existing MRT/cumulant, GEMM-step, and forward-equivalence
  suites: `155 passed`, `3 warnings`, return code `0`;
- recomputed every summary count from raw JSON rows;
- compared local and separate-environment results;
- ran syntax compilation, `git diff --check`, and the strict site-information scan.

## Severity-ranked findings

### Blocking correctness or security issues

None found in the reviewed scope.

### Non-blocking findings

1. **Low — device synchronization.** The tensor branch uses scalar `bool(...)` checks, which can
   synchronize an accelerator. The previous implementation already used a scalar `bool(...)` finite
   check, so this change does not introduce a new synchronization point. Evidence: source diff and
   the existing validation pattern.
2. **Low — inert cumulant key.** `omega_odd` is inert for the current D3Q19 operator. The tests
   explicitly require zero AD and FD values rather than misreporting them as active gradients.
   Evidence: `test_valid_rate_ad_matches_central_difference`.
3. **Low — integer scalar tensors remain accepted.** The contract says "real scalar", so an integer
   scalar tensor with value `1` is valid. No gradient is expected for an integer tensor. This is
   intentional compatibility, not a bypass of the open-interval domain.
4. **Unknown — accelerator behavior.** No accelerator execution was performed. The validation uses
   device-neutral tensor operations, but this remains unverified.

## Checks not run

- full repository test suite;
- accelerator execution;
- long-time stability or production-scale simulation;
- independent review by another executor.

## Overstated claims check

The initial registration wording anticipated 42 baseline bypasses. Measurement found only 28 silent
acceptances; NaN and infinity were already rejected. The baseline artifact and claim note preserve
the measured `28/42` result. No claim is made that the full suite or an accelerator passed.

## Disposition and remediation

**Approve with notes, pending independent review.** No blocking remediation is required. Follow-up
work may add accelerator coverage and a full-suite run, but neither is necessary for the localized
input-contract fix.
