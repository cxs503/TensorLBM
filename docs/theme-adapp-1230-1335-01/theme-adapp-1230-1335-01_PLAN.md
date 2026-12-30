# Adversarial audit plan: full-SUBOFF BF16 long-horizon evidence gate

Task key: `theme-adapp-1230-1335-01`

## Decision and scope

Decide whether the archived `theme-adapp-1230-1024-11` BF16 backward evidence is safe to reuse as a source-bound input to SUBOFF geometry-optimization error budgets. The audit is read-only with respect to the numerical solver and the archived evidence. It adds a stricter bundle gate and mutation regressions.

The numerical reference remains the archived FP64 AD chain. Central finite difference is an independent derivative check at 40 and 160 steps. This audit does not compare against towing-tank data and does not establish SUBOFF drag accuracy or engineering usability.

## Predeclared mutation set

The following 12 single-concept mutations are fixed before running the audit:

1. `all_threads_2`: change every recorded thread count from 1 to 2.
2. `all_threads_8`: change every recorded thread count from 1 to 8.
3. `tool_source_rollforward`: append a comment to a temporary copy of the old checker and update the payload source hash to that copy.
4. `solver_source_drift`: change the bundled SHA-256 for `src/tensorlbm/suboff_ad.py`.
5. `evidence_hash_drift`: change the bundled SHA-256 for the archived `results.json`.
6. `verification_hash_drift`: change the bundled SHA-256 for `verification.json`.
7. `repeat_gradient_coordinated`: change the 160-step BF16 gradient and its repeat together, then recompute all derived fields.
8. `fd_loss_coordinated`: change one FD loss and its derived gradient/metrics together within the existing pass threshold.
9. `forward_loss_coordinated`: add the same offset to all three 320-step forward losses.
10. `duplicate_pass_key`: duplicate the root `pass` key in raw JSON, with the last value equal to the canonical value.
11. `audit_environment_drift`: change the audit-environment Torch version without changing its sidecar.
12. `overstated_acceptance`: set `engineering_acceptance` to true.

## Predeclared acceptance criteria

- The old payload-only checker must falsely accept at least 6 of the 12 mutations.
- The new strict bundle gate must reject all 12 mutations.
- The new strict bundle gate must accept the canonical bundle and 4 legal controls: sorted-JSON roundtrip, reversed provenance-map order, reversed gradient-dictionary order, and a deep-copy roundtrip.
- Independent NumPy recomputation of all gradient relative-L2 values, FD gradients, and summary metrics must differ from the archived values by at most `1e-12` absolute.
- At least 20 pytest cases must pass.
- The one-command `--check` must return 0 for the canonical bundle.
- Every added or modified file must return `[]` from the strict site scan.

## Variables and confounders

- Held fixed: archived raw losses, gradients, FD records, thresholds, geometry parameters, and numerical source files.
- Changed under audit: evidence provenance and internally consistent summary fields only.
- Confounder: the original run did not record Python/Torch/NumPy versions. The new bundle records the audit environment separately and explicitly does not retroactively attest the original environment.
- Confounder: the old checker hashes only itself. The new gate pins the checker plus the direct numerical dependency chain and archived sidecars.

## Resource and safety limits

Container CPU only; no remote CPU or GPU jobs; no solver rollout is rerun. Temporary files for the two file-format mutations are created outside the worktree and are not archived.

## Interpretation limits

A strict-gate acceptance means the archived numbers are internally consistent and bound to the pinned source/evidence identities. It is not independent-model verification, experimental validation, or engineering acceptance.
