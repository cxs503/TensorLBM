# T10 GEMM evidence-gate adversarial audit

## Decision and alternatives

**Decision:** can the existing GEMM/eager evidence verifier be used as a strict machine gate for SUBOFF fast-path selection evidence?

**Alternatives:**

1. Keep the current verifier and default JSON parser.
2. Add a strict wrapper that rejects ambiguous JSON, freezes JSON types, enforces the root schema, and independently recomputes the deterministic small-K probe.

## Hypothesis and predeclared acceptance

- The current gate falsely accepts at least 5 of 12 predeclared evidence mutations without crashing.
- The strict gate rejects all 12 mutations, accepts the real archived evidence, and accepts 4 legal controls.
- The recomputed small-K probe matches the archived probe exactly; three repeated recomputations have zero spread.
- A one-click strict `--check` returns 0 for the real evidence and 1 for a duplicate-key JSON file.
- No threshold is changed after seeing results.

## Case and unit of analysis

The unit of analysis is one evidence bundle for the frozen FP64 D3Q19 GEMM/eager case: 20 steps, grid `[8, 10, 20]`, relaxation time 0.8, inlet speed 0.08, soft-sphere radius 2.3, epsilon 0.02, seed 23, and dispatcher backends `torch` and `smallk`.

The audit changes only evidence representation or one evidence field per mutation. Source files, thread count, probe seed, probe shapes, and numerical thresholds remain fixed.

## Mutation catalogue

1. Duplicate `all_pass` key in raw JSON.
2. Extra root-level engineering-acceptance claim.
3. Frozen `case.steps` changed from integer `20` to float `20.0`.
4. Frozen `case.rho0` changed from float `1.0` to boolean `true`.
5. Small-K probe summary drifted to `1e-12`.
6. Small-K probe shape component changed from integer to float.
7. Schema version changed from integer to float.
8. Relative-error threshold changed.
9. One archived drag-history sample perturbed.
10. One source hash changed.
11. Raw JSON contains a non-finite `NaN` token.
12. Required root key removed.

## Metrics and analysis

For every mutation record:

- old-gate acceptance and error type;
- strict-gate acceptance and error type;
- crash count, defined as an exception outside the declared evidence/JSON rejection types.

For legal controls record strict-gate acceptance. For the probe record exact dictionary equality and repeated-run maximum absolute spread.

The decision rule is fixed: strict-gate accepted mutations must be 0; old-gate false accepts must be at least 5; old-gate crashes must be 0; legal controls accepted must be 4/4.

## Repetitions and environment

Each mutation is evaluated once because it is a deterministic contract check, not a stochastic performance measurement. The deterministic probe is recomputed three times to check bitwise stability. The run records Python and torch versions, thread count, source SHA-256 values, and the archived evidence SHA-256.

## Scope and independence limitations

This is a development-side adversarial review of software evidence integrity. It does not validate physical drag accuracy, large-grid performance, production deployment, or engineering acceptability. The executor shares the model family of the earlier T10 implementation and audit; independent model-family verification remains pending.

## Safety and resource limits

The audit uses only the archived microscopic evidence and four tiny deterministic matrix products. It does not run a flow simulation, access remote compute, modify production services, or relax any numerical tolerance.
