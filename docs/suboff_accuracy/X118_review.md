# X118 adversarial review — X10 dynamic-pressure repair proposal

## Reviewed object and independence

Reviewed the X10 staircase implementation and report, the production fast-path force/normalization helper, the strict X86 stationarity gate, and the X118 repair/evidence bundle. The reviewed base commit is `433f7fef32bbf6a6c86d2321fbbb3edf9f443295`; exact source SHA-256 values are bound in `X118_normalization_fix.json`.

Independence limitation: this review was designed and executed by the same agent that implemented X118. No second model or external reviewer has reproduced it. Source hashes provide identity, not independence.

## Scope and checks performed

- 24 legal API combinations through old X10, repaired X118, independent algebra, and the production piDL helper.
- 18 predeclared invalid inputs, all required to fail closed.
- Six additional overflow/underflow/zero-ratio probes added after self-review.
- Two real local production-path micro-runs: L=40/60, Re=1000, 30 steps after 5 warmup steps, one force sample per step.
- Seven predeclared evidence mutations, all required to be rejected.
- X118 pytest: 77 passed, 1 third-party deprecation warning.
- Existing X10 pytest: 17 passed, 1 third-party deprecation warning; the old coefficient tests do not kill the normalization defect.
- X118 `--check`: passed with zero errors.
- Strict content scan: all added repository files returned `[]`.

## Severity-ranked findings

### HIGH X118-F1 — the old X10 coefficient is not the frozen C_T

For the same raw lattice force, old X10 divides by area only. The frozen coefficient divides by `0.5*rho0*u_in^2*S_lu2`. The old/correct ratio is therefore `q*L^2`, not a universal constant.

Evidence: **2.88 at L=40** and **6.48 at L=60** for `u_in=0.06`, `rho0=1`; maximum identity error over the 24-case matrix is **2.907e-16**. The repaired API matches independent algebra and the production piDL helper within **2.907e-16**.

### HIGH X118-F2 — the micro-runs cannot support a valid C_T claim

Both real micro-runs are **not stationary**. Warmup is **0.00125 FTT** at L=40 and **0.000833333 FTT** at L=60; both have **0** complete post-warmup flow-through blocks and **null** CI95. X118 therefore asserts no valid C_T and no physical accuracy claim.

### MEDIUM X118-F3 — summary and file tail means differ at serialization precision

The production summary keeps full floating-point precision while the force file stores seven decimal digits. The relative difference is **2.605e-08** at L=40 and **1.011e-08** at L=60. The first test attempt incorrectly demanded `1e-12` equality and failed **1/71**. The evidence now uses the reproducible file-tail mean for all coefficient replays and retains the summary difference as a diagnostic; no tolerance was relaxed to make a normalization claim pass.

### INFO X118-F4 — existing X10 tests assert the incomplete formula

The unchanged X10 suite passes **17/17** while F1 remains. Its coefficient tests compare against the same area-only expression, so they are implementation-consistency tests rather than invariant tests.

## Additional hardening

Self-review found that finite but extreme positive inputs could overflow/underflow dynamic pressure or area and silently return zero or non-finite coefficients. X118 now rejects non-finite/non-positive intermediate dynamic pressure and area, non-finite coefficient results, and zero force in ratio audits. Six dedicated tests cover these cases.

## Overstated claims and checks not run

- No physical error against the experimental anchor is evaluated; the answer to “within 3%?” is **not evaluated**, not passed.
- No remote production run, grid/time convergence study, full repository test suite, or independent external review was performed.
- No pressure/friction decomposition is used.
- The repair is not wired into X10; integration remains a separate reviewed change.

## Disposition and remediation

**REQUEST CHANGES before X10 is used as a C_T evidence generator.** Keep X118 as the isolated reference repair and evidence bundle. Integration should replace both X10 denominators, state the area basis, record the reproducible force source, and attach a machine-readable stationarity result before exposing a valid C_T. X118 itself is ready for independent review; the executor does not self-approve.
