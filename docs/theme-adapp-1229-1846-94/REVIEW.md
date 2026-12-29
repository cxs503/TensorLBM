# Adversarial self-review

## Reviewed artifact

- Source change: `src/tensorlbm/gemm_step.py`.
- Reproducer: `examples/theme-adapp-1229-1846-94_precision_contract.py`.
- Regression tests: `tests/test_theme_adapp_1229_1846_94_precision_contract.py`.
- Raw evidence: `docs/theme-adapp-1229-1846-94/baseline.json` and
  `docs/theme-adapp-1229-1846-94/results.json`.

## Independence limitations

This is an author self-review. The author and reviewer share the same task
context and assumptions; it is not an independent cross-author or
cross-model review. The disposition therefore remains pending independent
review.

## Scope and checks performed

- Reconstructed the public call path for BGK, MRT and cumulant collisions.
- Reproduced the pre-fix defect: all six non-BGK invalid precision requests
  were accepted, while the four legal AD/FD paths passed.
- Added fail-closed validation before collision execution and updated the
  public docstring.
- Re-ran the same audit after the fix: six of six invalid requests raised a
  contract `ValueError`; four of four legal paths passed.
- Ran the new suite: 17 passed.
- Ran related GEMM/MRT/cumulant/mixed-AD/shared-VJP suites: 58 passed.
- Ran both groups together: 75 passed.
- Checked that the CLI writes both JSON and a report rendered from that JSON.
- Checked failure semantics using the retained pre-fix record: the same
  script exits one when the contract is violated.

## Findings

### Blocking correctness or security issues

None found within the declared scope.

### Non-blocking findings and residual risks

1. **Mixed precision remains BGK-only.** This is now explicit and
   fail-closed, but no MRT/cumulant mixed-precision backward was added.
   Severity: low; likelihood: certain if requested; affected scope: users of
   non-BGK mixed backward. Remediation: implement and verify a non-BGK
   mixed VJP in a separate change.
2. **BF16 execution is not covered.** The audit verifies rejection for
   non-BGK BF16 and preserves the existing BGK backend/hardware gate, but it
   does not run a BF16 backward. Severity: low; likelihood: n/a for this
   change; affected scope: performance claims. Remediation: run the existing
   accelerator BF16 suite where supported.
3. **The gradient reference is discrete and periodic.** It does not prove
   continuum sensitivity, boundary-condition correctness, or production
   stability. Severity: low; likelihood: n/a; affected scope: interpretation.
   Remediation: retain the stated limitation and use the dedicated SUBOFF
   validation cases for physical claims.

## Checks not run

- Full repository test suite: `not_run`.
- Accelerator execution and BF16 backward: `not_run`.
- Performance, memory, distributed, boundary, soft-solid and long-rollout
  validation: `not_run`; no such claim is made.
- Remote execution: `not_run`; no remote resource was requested.

## Overstated claims check

The guide claims only fail-closed API behaviour and agreement for the small
discrete periodic audit. It does not claim new mixed-precision support,
accelerator speedups, continuum accuracy, or experimental agreement.

## Disposition

**Pending independent review.** The author self-review found no blocking
issue in the scoped change; acceptance remains **待独立复核**.
