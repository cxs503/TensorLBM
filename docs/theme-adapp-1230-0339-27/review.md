# Adversarial review: archived SUBOFF AD sensitivity evidence

## Reviewed identities and scope

- Source commit used for the independent run: `a2837f873cddee04ff3dccf857b68d2cc9497357`.
- Audit script SHA-256: `a37cd19a64f1d3ccaec2abf88cb8ad5eccc8c9337b7a21dffdbb5d956303c82c`.
- Frozen archived evidence SHA-256: `b36f4f4aa9a669d3c756cb217ee741ead190deaa6f65fcf8dcc0c80f1cccb670`.
- Reviewed artifacts: `raw_audit.json`, `results.json`, `mutations.json`, `legacy_reproduction.json`, `report.md`, `pytest.json`, and `check.json` in this directory.
- Execution path reconstructed independently from the solver APIs: one baseline rollout, two AD backward passes, and fresh positive/negative rollouts for all seven axes.

## Independence limitations

This review and the implementation were produced by the same executor. It is not an independent model-family verification. The work used the CPU runner and a small startup-transient grid; it did not use an experimental drag reference, a production grid, GPU execution, distributed execution, or the full repository test suite.

## Severity-ranked findings

| severity | status | finding | evidence and reproduction |
|---|---|---|---|
| High | confirmed | The historical 5% rule is not a safe evidence gate: it accepted all predeclared corruptions, including non-finite gradients and provenance changes. | `mutations.json`: legacy raw rule `16/16` false accepts; strict gate `16/16` rejects. Reproduce with the tool `mutations` subcommand. |
| High | confirmed | The archived result is not self-verifying: it omits raw positive/negative losses, repeated AD, complete solver configuration, and script/raw hashes. | `docs/evidence/ad_opt1/m36124_sensitivity.json` contains only summary gradients, errors, and rankings; `raw_audit.json` shows the additional raw records required by the strict gate. |
| Medium | confirmed by source inspection | The historical script prints `FAIL` but has no non-zero exit path for that branch, so automation cannot distinguish success from failure by return code. | `examples/m36124_suboff_ad_sensitivity.py` lines 185–188 only print; `main()` returns no status. Runtime exit-code reproduction was not run. |
| Medium | confirmed | Numerical reproduction is thread-reduction sensitive at the last bits; exact reproduction requires the legacy execution configuration. | Independent one-thread rerun maximum absolute difference `1.7763568394002505e-11`; separate legacy reproduction exact `True` with maximum difference `0`. |
| Low | confirmed | The historical FD helper restores a mutated parameter by arithmetic rather than `finally`, so an exception can leave the geometry perturbed. | `examples/m36124_suboff_ad_sensitivity.py` lines 40–55; no exception-path test was run. |

## Checks performed

- Real `L=12`, 50-step solver rerun with seven AD and seven central-FD gradients.
- Exact separate legacy-script reproduction against the frozen archive.
- Two AD backward passes compared exactly.
- FD gradients recomputed from raw positive/negative losses.
- Drag normalisation, finite-value, type, configuration, hash, and ranking checks.
- Sixteen predeclared adversarial mutations.
- Pytest: `29` tests, `0` failures, `0` errors, `0` skipped.

## Checks not run

- Full repository test suite: **not_run**.
- Production `L=120` or larger geometry-optimization loop: **not_run**.
- GPU, distributed AD, mixed-precision backward, and long-time stability: **not_run**.
- Comparison with experimental SUBOFF resistance: **not_run**; no qualified experimental reference was supplied for this gradient audit.
- Independent model-family verification: **not_run**.

## Overstated claims to avoid

The historical `PASS` means only that one small-grid AD/FD comparison satisfied a 5% summary rule. It does not establish steady SUBOFF resistance accuracy, an engineering optimization priority, gradient validity for another geometry or thread configuration, or production usability.

## Disposition and remediation

**Request changes** for any downstream use that treats the historical 5% summary as an engineering evidence gate. **Approve with notes** the archived result as a historical diagnostic only. Use the new strict raw-loss gate, pin and record the execution configuration, retain the exact legacy reproduction, and require independent verification before any engineering claim.
