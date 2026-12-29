# X114 adversarial review — X10 Reynolds staircase

## Reviewed object and independence

Reviewed the X10 staircase implementation, its report, its 17-test suite, the production fast-path force/normalization helper, and the strict X86 stationarity gate. Exact source identities are bound by SHA-256 in `X114_x10_normalization_audit.json`.

Independence limitation: this review was designed and executed by the same agent that implemented X114. No second model or external reviewer has reproduced it. Source hashes provide identity, not independence.

## Scope and checks performed

- Six real production-path micro-runs: L=40/60, Re=1000/sqrt(1e7)/10000, 40 steps after 8 warmup steps, one force sample per step.
- Independent dynamic-pressure normalization and comparison with both X10 coefficient functions and the production piDL helper.
- Strict stationarity replay with `flow_through_steps = nx/u_in`.
- Twenty-five predeclared single-defect evidence mutations; 25/25 rejected.
- X114 pytest: 45 passed, 1 third-party deprecation warning.
- Existing X10 pytest: 17 passed, 1 third-party deprecation warning.
- Strict site scan: 5/5 files returned `[]` before this review file was added; this file is scanned separately.

## Severity-ranked findings

### HIGH X114-F1 — X10 omits dynamic pressure and lattice length squared

For the same raw lattice force, X10 divides only by `S/L^2`. The frozen coefficient is `C_T = fx / (0.5*rho0*u_in^2*S_lu2)`. Therefore `X10/correct = q*L^2`, not a universal constant.

Evidence: the ratio is **2.88** at L=40 and **6.48** at L=60 for `u_in=0.06`, `rho0=1`; maximum relative identity error over six runs is **8.881784197001252e-16**. The production piDL helper matches the independent formula to **2.8928312919008234e-16**.

Reproduction: `PYTHONPATH=. python3 tools/suboff_accuracy/x114_x10_normalization_audit.py --check`.

### HIGH X114-F2 — X10 output is not eligible to be called a valid C_T

All six audit runs are **not stationary**. Warmup is only **0.002 FTT** at L=40 and **0.0013333333333333333 FTT** at L=60; there are **0** complete flow-through blocks and CI95 is **null**. X10 labels its own smoke output “未定常”, but its result schema still exposes `C_T_analytical` and `C_T_pidl` without a machine-readable stationarity qualification.

### MEDIUM X114-F3 — the tail sampler can silently reduce to one sample

The production logger records the first step, every `log_every` steps, and the final step. X10's report smoke configuration (`steps=50`, `log_every=10`) produces **6** samples and the `max(1, n//10)` tail rule retains **1**. The six X114 runs log every step and retain **4** tail samples. A field named `fx_mean_tail` is therefore not evidence of a statistically meaningful tail mean.

### MEDIUM X114-F4 — the X10 report misstates the production physics

The report says “D3Q19 MRT (default)” and “周期边界”. The reviewed production source implements **BGK** collision, **inlet/copy outlet** in x, **free-slip walls** in y, and **periodic z** only. The source-contract section in the evidence records both mismatches.

### INFO X114-F5 — the existing tests assert the implementation, not the invariant

The existing X10 suite passes **17/17** even though F1 is present. Its coefficient tests compare `compute_ct_analytical(fx)` with `fx / ANALYTICAL_AREA_RATIO`, which is the same incomplete formula. No test compares against `fx / (q*S_lu2)` or the production helper.

## Prediction integrity

The initial preregistration predicted a universal X10/correct ratio of 555.5555555556. A pre-solver static derivation falsified that prediction: production `fx` is a raw lattice force, so the ratio is `q*L^2`. The original prediction is retained in `X114_prereg.json`; an update before any solver run records the revised 2.88/6.48 prediction. The revised prediction is confirmed by all six runs.

## Overstated claims and checks not run

- X10's coefficient fields are not validated C_T values.
- No physical error against the main experimental anchor is evaluated; the answer to “within 3%?” is **not evaluated**, not passed.
- No remote production run, grid/time convergence study, primary-source re-transcription, or independent external review was performed.
- No pressure/friction decomposition is used.

## Disposition and remediation

**Request changes before X10 is used as a C_T evidence generator.** X114 is a scoped reference audit and is pending independent review.

Remediation for X10:

1. Normalize raw force with `C_T = fx / (0.5*rho0*u_in^2*S_lu2)` and state the area basis explicitly.
2. Add a machine-readable stationarity result and suppress valid-C_T claims when the strict gate fails.
3. Record the number of tail samples and require a predeclared minimum.
4. Correct the collision and boundary description.
5. Add an invariant test against the production helper and an independent dynamic-pressure formula.
