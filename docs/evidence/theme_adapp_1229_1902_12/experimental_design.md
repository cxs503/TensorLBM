# theme-adapp-1229-1902-12: experimental design

## Decision and alternatives

The decision is whether `differentiable_step_gemm` should reject non-conserved MRT/cumulant
relaxation rates outside the open interval `(0, 2)`.

Alternatives considered:

1. keep the existing finite-only check;
2. validate the rate domain at the public differentiable-step boundary;
3. push the same validation into every lower-level collision implementation.

Alternative 2 was selected because it protects the AD application contract with one localized change
and leaves the lower-level research kernels unchanged.

## Hypothesis and outcomes

Hypothesis: the current public boundary silently accepts negative, zero, and greater-than-two
non-conserved rates, while adding a finite-real `(0, 2)` check removes those acceptances without
changing valid-rate derivatives.

Primary outcomes:

- invalid-rate fail-closed count, target `42/42`;
- valid-rate AD/central-difference pass count, target `21/21`;
- maximum valid-rate relative gradient error, target `<= 1e-6`;
- related regression tests, target at least `21` new tests and no failure in the selected existing
  AD/GEMM suites.

## Baseline and control

`before.json` is the pre-change baseline. It records `28/42` invalid rates silently accepted with
finite output and `14/42` already rejected because they were non-finite. The valid-rate rows are the
control: they exercise the same state, objective, and finite-difference stencil before and after the
change.

## Predeclared thresholds and stopping rule

- rate domain: finite real scalar and `0 < rate < 2`;
- invalid cases: seven exposed keys times six invalid values equals `42`;
- valid cases: seven keys times three legal values equals `21`;
- AD/FD relative error: `<= 1e-6`, normalized by `max(abs(FD), 1e-12)`;
- stop if any invalid case remains accepted, any valid case exceeds the gradient threshold, or a
  selected regression suite fails.

## Controlled and changed variables

Changed: only the public `collision_rates` validation branch. Controlled: deterministic FP64
non-equilibrium populations on a `4 x 4 x 4` grid, `tau = 0.9`, the same squared-field objective, and
the same central-difference step `1e-6`.

## Repetition rationale and confounders

This is a deterministic contract audit, not a statistical performance study. Every exposed key and
boundary class is enumerated. The full audit is repeated in a separate execution environment to
check that the conclusion does not depend on one local numerical path. The maximum AD/FD error
changes slightly between executions (`2.05e-7` locally and `1.20e-7` in the separate environment), but
both are far below the predeclared `1e-6` threshold. No timing or throughput claim is made.

## Environment and analysis

Local evidence used Python 3.11.6 and PyTorch 2.7.1 on a CPU runner. The separate execution used the
same staged source and tests; its library versions were not captured. Analysis is direct enumeration
of raw rows: counts are recomputed from the JSON arrays, and the maximum gradient error is the
maximum row value. No outliers are excluded.

## Safety and resource limits

The audit uses a `4 x 4 x 4` single-step state and no remote simulation campaign. It does not modify
production services, credentials, or existing test assertions.

## Interpretation limits

The result establishes the input contract and gradient preservation for the enumerated FP64 CPU
cases. It does not establish accelerator behavior, full-suite compatibility, long-time stability, or
performance. The D3Q19 `omega_odd` key is inert in the current operator; its zero AD and FD gradients
are asserted explicitly rather than treated as evidence of an active derivative.
