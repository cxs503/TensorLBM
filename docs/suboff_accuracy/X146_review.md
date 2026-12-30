# X146 — adversarial review of the inlet-profile sensitivity evidence

## Reviewed artifacts

- Run-code commit: `37471c7e4` (`Add SUBOFF inlet-profile sensitivity micro experiment`).
- Evidence: `docs/suboff_accuracy/X146_inlet_profile_sensitivity.json` and `.md`.
- Preregistration snapshot: `docs/suboff_accuracy/X146_prereg.json`.
- Tool/tests: `tools/suboff_accuracy/x146_inlet_profile_sensitivity.py` and `x146_test_inlet_profile_sensitivity.py`.

## Independence limitations

The same executor designed, ran, and reviewed this experiment. No second model, human reviewer, or independent rerun was available. The review therefore challenges internal consistency and claim scope; it is not independent engineering verification.

## Scope and checks performed

- Reconstructed all 10 run identities, 600 post-warmup C_T samples, 600 force samples, 4 profile comparisons, 2 baseline repeats, geometry records, and stationarity triples from the checked-in JSON.
- Confirmed 10/10 runs completed 80 steps with finite histories.
- Confirmed 2/2 production baseline repeats are bitwise identical.
- Confirmed all runs use domain flow-through `2L/u_in`, not hull-length flow-through.
- Confirmed 4/4 profile comparisons exceed the predeclared 2% tail threshold.
- Ran 53 targeted tests and 256 related stationarity/boundary tests; all passed.
- Ran `--check`, `py_compile`, `git diff --check`, and strict site scans; all clean.

## Severity-ranked findings

### F1 — HIGH (claim-scope blocker) — No run is stationary

All 10 runs have warmup below two domain flow-throughs and zero complete domain-flow-through blocks. CI95 is therefore unavailable. The 77.782779% maximum tail difference is a transient micro-scale sensitivity, not a steady drag error bound.

**Remediation:** do not place this number in the SP1 error budget as a main-anchor bias. A longer, stationary study is required before quantifying a physical inlet-profile error.

### F2 — MEDIUM — The largest micro difference grows rather than decays

For L=20 parabolic versus uniform, the late/early absolute-difference ratio is 1.2852526. This violates the predeclared persistence expectation and indicates transient amplification in this short run.

**Remediation:** retain as evidence that the inlet perturbation excites a strong transient; do not interpret the sign or magnitude as an asymptotic profile effect.

### F3 — MEDIUM — Profiles are controlled perturbations, not calibrated developed inflow

The parabolic and 1/7-power-law profiles are separable synthetic shapes normalized to the same discrete bulk speed. They isolate profile shape but are not a validated SUBOFF inflow specification.

**Remediation:** use a measured or independently calibrated developed inflow profile for any engineering confirmation run.

### F4 — LOW — Uniform equilibrium inlet is not identical to production far field

The production-versus-uniform tail difference is 4.9305428% at L=20 and 0.0975279% at L=30. Profile-shape comparisons correctly use the uniform equilibrium arm as the control, but the production arm should not be treated as interchangeable with it.

**Remediation:** keep the control distinction explicit in downstream summaries.

### F5 — LOW (remediated) — Initial `--check` did not bind Markdown to JSON

The first implementation validated JSON only. The final implementation compares checked-in Markdown with the validated renderer, and a regression test enforces the binding.

**Remediation status:** complete in the final worktree.

## Checks not run

- Main-anchor Re=1.1647e7 computation or experimental C_T comparison.
- Runs long enough to reach two warm-up flow-throughs and eight sampled blocks.
- Grid-convergence or inlet-development-length study.
- Remote or GPU computation.
- Independent second-model review.
- Concurrency, permissions, rollback, and resource-exhaustion testing.

## Overstated claims avoided

- No C_T is claimed stationary or experimentally accurate.
- No micro-scale difference is claimed to be a main-anchor error bound.
- No engineering acceptance or independent verification is claimed.
- No remote compute or physical solver validation beyond the documented local micro runs is claimed.

## Disposition

**Approve with notes as micro-scale sensitivity evidence only.** The predeclared rule is supported: 4/4 tail differences exceed 2%, and 1/4 is persistent under the 0.8 ratio rule. Engineering use remains **待独立复核** and requires a longer stationary experiment.
