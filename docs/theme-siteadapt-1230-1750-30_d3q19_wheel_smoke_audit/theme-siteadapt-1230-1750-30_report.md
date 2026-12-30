# D3Q19 wheel-smoke evidence gate: residual adversarial audit

## 1. Case introduction

The subject is the production D3Q19 extension of the repository-local wheel smoke suite. A canonical run executes five real checks: package import, safe linear algebra, common GEMM, a D2Q9 single step, and a D3Q19 production/reference step. The D3Q19 case uses the existing deterministic tiny lattice, one relaxation parameter, one thread, and fixed input/output hashes.

The engineering concern is provenance and fail-closed behavior, not hydrodynamic accuracy. A saved smoke report must not be accepted when the suite reproducibly fails, when the JSON is ambiguous, when its timing account is internally impossible, or when the solver runtime source has drifted. The audit is scoped to `infra-for:suboff`: it protects the portability evidence used before the SUBOFF production fast path is trusted.

Base revision: `13787396ffd645cfd90d0fb932f4801c7a842750`.

## 2. Method

The audit predeclared 16 single-concept mutations and six legal controls before running the comparison.

1. Run the real five-check smoke suite and build a strict bundle containing the report plus a SHA-256 manifest of 1,589 Python runtime/tool source files.
2. Recompute the four base-check metric dictionaries and the D3Q19 input hash, output hash, mass drift, reference error, stream/roll error, and summary from a fresh deterministic execution.
3. Apply each mutation to a deep copy of the canonical bundle. Record whether the existing `validate_report` or `check_evidence` accepts it and whether the cumulative strict gate rejects it.
4. Run six legal controls: canonical serialization, pretty whitespace, shifted but consistent timestamps, timezone-offset serialization, integer duration accounts, and sorted keys.
5. Reproduce two additional witnesses end to end: a comment-only solver-source change followed by the old replay gate, and a forced candidate import failure.

The strict gate adds duplicate-key rejection, non-finite JSON constant rejection, nested timestamp/duration consistency, mandatory PASS for acceptance, and exact runtime-source manifest binding. It does not replace independent engineering acceptance.

## 3. Results

| Quantity | Result | Evidence |
|---|---:|---|
| Real smoke checks passed | 5/5 | `baseline.summary` |
| Predeclared mutations accepted by old gate | 16/16 | `mutations[*].old_accepted` |
| Predeclared mutations rejected by strict gate | 16/16 | `mutations[*].strict_accepted` |
| Legal controls accepted by strict gate | 6/6 | `controls[*].strict_accepted` |
| Base metric dictionaries recomputed equal | 4/4 | `recomputed.base_metrics_match` |
| D3Q19 mass relative drift | 0.0 | `recomputed.mass_relative_drift` |
| D3Q19 reference max abs error | 1.6653345369377348e-16 | `recomputed.reference_max_abs_error` |
| D3Q19 stream/roll max abs error | 0.0 | `recomputed.stream_roll_max_abs_error` |
| Comment-only solver drift: old replay rc | 0 | `additional_findings.source_drift.check_returncode` |
| Forced import failure: structured report written | no | `additional_findings.import_failure.structured_report_written` |
| Pytest | 33 passed, 3 warnings | sanitized pytest receipt |

The old source identity remained unchanged across the solver-source drift witness, while the solver file hash changed. The old replay still returned zero. A forced import failure returned one and wrote no structured report because the existing strict base validator rejected the real failure environment before the D3Q19 wrapper could save it.

## 4. Figures

No figure is included. This is an evidence-gate and control-flow audit; the decisive artifacts are machine-readable mutation rows, hashes, return codes, and test output. A field plot would not add evidence about JSON ambiguity, replay semantics, timing consistency, or source provenance.

## 5. Severity-ranked findings and limitations

| Severity | Finding | Scope / remediation |
|---|---|---|
| Critical | A coherent reproducible FAIL can be returned as `ok: true` by the old replay gate. | Any use of `--check` as a pass gate. Require PASS in the strict gate. |
| High | The old source identity hashes smoke tools but not solver runtime source; comment-only solver drift passes replay. | Provenance of all five checks. Bind the complete runtime manifest. |
| High | Default JSON parsing accepts shadowed duplicate keys and a shadowed NaN constant. | Evidence ambiguity and non-reproducible raw bytes. Use strict parsing. |
| Medium | Nested timing accounts can contradict timestamp intervals while passing the old validator/replay. | Resource accounting and run identity. Validate interval containment and duration bounds. |
| Medium | A real candidate import failure crashes the existing wrapper without a structured honest-failure report. | Failure observability. The strict bundle gate fails closed; the subject wrapper still needs a separate fix. |

Limitations: the timing tolerance is 1.0 s because the subject timestamps have second resolution; the manifest intentionally binds the whole Python package and smoke/audit tools, so unrelated source changes invalidate old bundles; the audit does not claim physical SUBOFF accuracy or independent engineering approval.

## 6. Error judgment and disposition

There is no experimental or literature baseline in this task, so the question “is the physical error below 3%?” is not applicable and no physical-accuracy claim is made. For the deterministic quantities that do have references, the input/output hashes match exactly, mass drift is 0.0, stream/roll error is 0.0, and reference error is 1.6653345369377348e-16; these are roundoff-level identities, not a 3% engineering tolerance.

Disposition: **request changes** to the subject evidence gate. The cumulative strict gate reproduces all predeclared counterexamples and preserves all legal controls, but independent review and a separate fix for structured import-failure reporting remain pending.
