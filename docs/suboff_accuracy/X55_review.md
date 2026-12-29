# X55 adversarial review

## Reviewed identity and artifacts

- Reviewed commit: `33d6f10e3` (short identity; branch-local commit).
- Tool: `tools/suboff_accuracy/x55_normalization_provenance.py`, SHA-256 `f712bc4e11d629834eca7de2162cae339a047b39b5abe214ca0ebe958d3db404`.
- Tests: `tools/suboff_accuracy/x55_test_normalization_provenance.py`, SHA-256 `002eaef6a775ead498cd6bded58713d884fb95edfb2650345cb0856524a064a3`.
- Evidence: `docs/suboff_accuracy/X55_normalization_provenance.json`, SHA-256 `2ab531c9c9798d5afef1cf20e64bc6e6e7f2d1d39f2043a9f615a73d962abdfd`.
- Rendering: `docs/suboff_accuracy/X55_normalization_provenance.md`, SHA-256 `b2a370b30cd0d96e1ef156ad79b6676153a64c9c7cb02e199973f7f0ad42f5a4`.

## Independence limitations

This is an executor self-review, not an independent review. The area quadrature is independent of the production derivative/trapezoid implementation, but it still uses the production hull-radius profile and configuration constant. A shared profile-definition error would therefore not be detected. No external reviewer, solver run, or remote computation was used.

## Scope and checks performed

- Reconstructed the coefficient path from raw force to πDL `C_D`, experimental-WSA `C_T`, and analytic-area `C_T`.
- Recomputed the analytic bare-hull area with two derivative-free frustum sums and Richardson extrapolation.
- Bound the audit to SHA-256 hashes of the case, X01 area evidence, X48 source/evidence, and all four raw benchmark runs.
- Exercised clean, WSA-mismatch, benchmark-mismatch, identity-mutation, source-hash mutation, missing-evidence, tampered-evidence, malformed-JSON, and invalid-input paths.
- Confirmed deterministic JSON/Markdown regeneration and fail-closed CLI behavior.

## Verification

- Explicit X55 suite: 39 passed, 1 third-party deprecation warning.
- All 11 SUBOFF test files explicitly: 246 passed, 21 subtests passed, 1 warning, rc=0.
- The X55 checker reproduces the saved JSON/Markdown and returns rc=1 because X55-F1 is a real blocking finding.
- An initial default directory collection with only `src` on `PYTHONPATH` failed on a pre-existing `tools` import; rerunning with the repository root included passed 45 tests. This invocation issue is disclosed rather than treated as a code failure.

## Severity-ranked findings

### X55-F1 — major, blocking

X48 describes its coefficients as protocol-basis `C_T`, but all four cases use the experimental WSA `5.998 m²`. The frozen protocol/SP0 convention and all four raw benchmark runs use the analytic bare-hull area. Re-expressing the same force with the analytic area increases every X48 `C_T` by `+0.10757322831813632%`; the recorded WSA-basis value has relative bias `-0.10745763267359099%`.

Evidence: `X55_normalization_provenance.json`, fields `x48_cases`, `benchmark_runs`, and `findings/X55-F1`. Reproduction: run the X55 checker; it reproduces the evidence and returns exit code 1 because the real repository has this blocking finding.

Remediation: relabel X48 as an experimental-WSA diagnostic or recompute it with the analytic bare-hull area before any protocol comparison.

### X55-N1 — note, non-blocking

Each raw benchmark run carries `benchmark_meta.wsa_m2 = 5.998 m²` while `configuration.reference_area_convention` and `result.reference_area` use the analytic area. The numerical path is correct, but downstream consumers must not use the metadata WSA as the solver normalization.

Evidence: four `benchmark_runs` entries in the JSON; all four match analytic scaling within `1.264e-9` relative error and none matches WSA scaling.

Remediation: document the metadata field as experimental reference data, not solver normalization.

### X55-L1 — limitation, non-blocking

The independent quadrature shares the production radius profile. The audit validates area integration and artifact provenance, not the hull profile itself.

## Checks not run

- Full repository test suite outside `tools/suboff_accuracy`.
- Any solver step, stationarity assessment, or physical `C_T` accuracy comparison.
- External independent review.
- Remote or GPU computation.

## Overstated claims

- X48's phrase “protocol-basis C_T” is not supported by its WSA denominator and should be narrowed.
- X55 does not claim that any simulated `C_T` agrees with the experiment; the audited X48 values are short transient diagnostics.
- The word “independent” in X55 refers to the quadrature, not to an independent reviewer or an independently re-derived hull profile.

## Disposition

Approve the X55 tool and evidence with notes for the scoped provenance audit. Request changes to X48 wording or normalization before downstream protocol use. Independent review remains pending.
