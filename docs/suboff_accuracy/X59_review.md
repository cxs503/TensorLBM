# X59 adversarial self-review

## Reviewed artifacts

- `tools/suboff_accuracy/x59_stationarity_gate.py`, SHA-256 `e207e9d220cbeb4f2aa8a118f3e90d53eb8100f622e6887e723df40f8aaa027b`.
- `tools/suboff_accuracy/x59_test_stationarity_gate.py`.
- `docs/suboff_accuracy/X59_stationarity_gate.json` and `.md`.
- Target comparison: `tools/suboff_accuracy/x53_stationarity_audit.py`, SHA-256 `14e47e063e0a31e26fda9f8fcd8f5e5cff53f9cc68d96f84fc1027e162af8e6f`.

## Independence limitations

- The implementer and reviewer are the same execution agent; this is an adversarial self-review, not an independent review.
- The gate implements the same frozen protocol text as X53 and X54. Agreement on that text is not an external statistical standard.
- The archived comparison is bound to the source hashes in the evidence JSON and must be rerun for other revisions.

## Scope and checks performed

- Reconstructed the X53 execution path for block counting, critical-value selection, split-half drift, trend, and CI95.
- Replayed 13 deterministic synthetic cases; X59 matched **13/13** predeclared expectations.
- Reproduced **2** X53 false positives and verified **2** repairs.
- Recomputed 4 archived `ct_cv` series; classification agreement with X46 is **4/4**, with maximum shared numeric relative difference **0**.
- Targeted pytest: **53 passed, 1 third-party deprecation warning**.
- Evidence `--check`: PASS.
- Explicit full SUBOFF regression before rebase (`pytest -q tools/suboff_accuracy/*test*.py`): **423 passed, 3 failed, 21 subtests passed, 1 warning**. After rebase, targeted rechecks confirm the same three unrelated stale expectations: one CH-H8 fast-path source-shape assertion and two X52 hard-coded candidate-count assertions (`316` expected versus `549` observed on the updated main). The X52 scanner uses tracked JSON files only, so the X59 additions do not affect that count; the inspected target sources are byte-identical to `origin/main`. A full post-rebase rerun exceeded the 120 s command limit and was stopped; the three failing tests were then rerun individually.

## Severity-ranked findings

### X59-F1 — high, fixed: fractional FTT truncation

Evidence: `flow_through_steps=10.5`, 80 post-warm-up samples, exact complete-block count **7**; X53 reports 8 and `stationary=true`, while X59 reports `not_stationary`.

Affected scope: any caller passing a non-integer lattice-step flow-through time.

Remediation implemented: count complete blocks with the untruncated FTT and map ideal-time boundaries explicitly.

### X59-F2 — high, fixed: normal approximation above 30 degrees of freedom

Evidence: 32 blocks give exact Student-t CI95 **1.0197567231982057%**, normal-approximation CI95 **0.98000000000000242%**, and critical value **2.0395134463964064**. X53 passes the counterexample; X59 rejects it.

Affected scope: any series with more than 31 FTT blocks and a true CI near the 1% threshold.

Remediation implemented: use the Student-t 97.5% quantile for every block count.

## Checks not run

- No flow-solver step, field solution, physical C_T, grid-convergence study, or experimental comparison.
- No remote compute was requested or consumed.
- No independent external statistical review was available.

## Overstated claims and limits

- Passing the registered corpus does not prove fail-closed behavior for every possible input or future protocol revision.
- Agreement with X46 on four archived series validates implementation consistency only; all four remain未定常 and are not physical-accuracy evidence.
- The fractional-FTT boundary convention is explicit but remains an interpretation of the protocol.

## Disposition

**pending independent review**. The executor does not self-approve. X59 is ready for independent review and should replace X53 for general protocol gating after that review.
