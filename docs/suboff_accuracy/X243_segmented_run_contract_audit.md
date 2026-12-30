# X243 — segmented-run Ct evaluator provenance audit

## Scope and identity

- Audited source: `src/tensorlbm/suboff_segmented_run.py` (sha256 `fda273848cbaff085dbb5a0ae1186830be4f18902e6baa6c890433d9ebec99b7`), function `evaluate_suboff_segmented_run`,
  consumer of the `suboff-d3q27-segmented-run-v1` manifest schema.
- Comparison implementations: in-tree `tensorlbm.suboff_campaign_artifact.build_suboff_campaign_audit_artifact`
  (same schema, strict provenance) and the X243 reference gate
  (`tools/suboff_accuracy/x243_segmented_run_contract_audit.py::strict_evaluate_suboff_segmented_run`).
- Audit base commit: `4f56ffdad`. No existing file was modified; the repair is proposed as a diff only.
- Fixtures: synthetic checkpoint chains (q=27, 2x2x6 per rank, torch.ones populations); no solver step and
  no remote job were executed.

## Findings (severity ranked)

- **F1 (HIGH, provenance)**: the evaluator returns an accepted Ct from manifest block sums that are never
  compared to the checkpoint cumulative accumulators (`friction_sum`, `pressure_sum`, `drag_samples`).
  A block whose `friction_sum` is +50% over the checkpoint delta yields `ct_total = 1.0` instead of the
  consistent `0.75` (+33.33% bias) and is still accepted; a checkpoint sample counter of 500 against
  120 claimed samples is accepted. The in-tree artifact auditor rejects both.
- **F2 (HIGH, block alignment / sample accounting)**: block sample ranges are only checked against the
  completed campaign end (`last <= previous_end`) and gate, never against the checkpoint boundaries, so a
  block that covers an interior sub-window (`81..160`, 80 samples, sums 80/40) is accepted and produces a
  plausible `ct_total = 0.75`; a single block may also swallow an internal checkpoint boundary.
- **F3 (HIGH, rank invariance / continuation state)**: with `world_size > 1` only the metadata dict is
  compared per rank; a rank-1 `friction_sum` that differs from rank 0 (120 vs 130) is accepted, and
  `target_mass`/`mass_cadence` may drift between consecutive boundaries (1.0 -> 1.1, cadence 10 -> 20)
  without rejection.
- **F4 (HIGH, state finiteness)**: `owned_populations` is only type/shape checked; NaN or Inf populations
  are accepted and a Ct is returned.
- **F5 (MEDIUM/LOW, type coercion)**: `_finite`/`_finite_positive`/`_integer` coerce booleans and numeric
  strings; `dynamic_pressure_wetted_area = True` becomes `1.0` and doubles the reported `ct_total`
  (0.75 -> 1.5, 2.0x). Numeric strings (`"2.0"`, `"120.0"`) and integral floats (`120.0`, `200.0`,
  checkpoint `step = 200.0`) are accepted. The in-tree artifact auditor shares the numeric-string/float
  acceptance (6/6 coercion mutants accepted there too); only the X243 gate rejects all six.
- **F6 (INFO, test-suite contract)**: the in-repo "valid" manifest fixture in
  `tests/test_suboff_d3q27_segmented_run.py` has all-zero checkpoint accumulators while its blocks claim
  sums of 120/60 over 120 samples; the legacy evaluator accepts it and the strict artifact auditor
  rejects it ("block must be exactly between adjacent checkpoint boundaries"). The lax contract is
  therefore encoded in the existing tests, which is why it survived.

## Three-way classification of the predeclared campaign

| case | severity | legacy | legacy ct_total | artifact | X243 strict | strict rejection |
|---|---|---|---|---|---|---|
| control_valid_1rank_2seg | control | accept | 0.75 | accept | accept |  |
| control_valid_2rank_2seg | control | accept | 0.75 | accept | accept |  |
| control_valid_1rank_3seg_2blocks | control | accept | 0.75 | accept | accept |  |
| mut_block_friction_sum_tampered | high | accept | 1 | reject | reject | friction_sum delta mismatch against checkpoint accumulator |
| mut_block_pressure_sum_tampered | high | accept | 1 | reject | reject | pressure_sum delta mismatch against checkpoint accumulator |
| mut_checkpoint_sample_counter_mismatch | high | accept | 0.75 | reject | reject | drag_samples delta mismatch against checkpoint accumulator |
| mut_block_range_interior_to_boundary | high | accept | 0.75 | reject | reject | block 0 must span exactly between adjacent checkpoint boundaries |
| mut_rank_accumulator_divergence | high | accept | 0.75 | reject | reject | rank friction_sum accumulator mismatch |
| mut_target_mass_boundary_drift | medium | accept | 0.75 | reject | reject | target_mass checkpoint-boundary continuation mismatch |
| mut_mass_cadence_boundary_drift | medium | accept | 0.75 | reject | reject | mass_cadence checkpoint-boundary continuation mismatch |
| mut_populations_nan | high | accept | 0.75 | reject | reject | checkpoint populations contain non-finite values: rank0000.pt |
| mut_populations_inf | high | accept | 0.75 | reject | reject | checkpoint populations contain non-finite values: rank0000.pt |
| mut_denominator_bool_coercion | medium | accept | 1.5 | accept | reject | dynamic_pressure_wetted_area must be a real number (got bool) |
| mut_denominator_string_coercion | low | accept | 0.75 | accept | reject | dynamic_pressure_wetted_area must be a real number (got str) |
| mut_block_friction_sum_string_coercion | low | accept | 0.75 | accept | reject | block 0 friction_sum must be a real number (got str) |
| mut_block_drag_samples_float_coercion | low | accept | 0.75 | accept | reject | block 0 drag_samples must be an integer (got float) |
| mut_segment_end_step_float_coercion | low | accept | 0.75 | accept | reject | segment 1 end_step must be an integer (got float) |
| mut_checkpoint_step_float_coercion | low | accept | 0.75 | accept | reject | checkpoint rank0000.pt step must be an integer (got float) |

Counts: controls 3/3 accepted by legacy, artifact and strict with `ct_total = 0.75`;
legacy accepted 15/15 mutations; X243 strict rejected
15/15; the in-tree artifact auditor rejected 9/15
(all provenance/state classes, none of the 6 type-coercion classes).

## Proposed minimal repair (diff only, not applied)

Delegate the Ct reduction to the existing strict auditor so the two consumers cannot disagree:

```diff
--- a/src/tensorlbm/suboff_segmented_run.py
+++ b/src/tensorlbm/suboff_segmented_run.py
@@ def evaluate_suboff_segmented_run(manifest, *, root):
-    ... (structural checks + block sum accumulation ...)
-    ct_friction = friction_sum / drag_samples / denominator
-    ct_pressure = pressure_sum / drag_samples / denominator
-    return SegmentedRunResult(True, previous_end, len(blocks), drag_samples,
-                              ct_friction, ct_pressure, ct_friction + ct_pressure)
+    from .suboff_campaign_artifact import build_suboff_campaign_audit_artifact
+
+    artifact = build_suboff_campaign_audit_artifact(manifest, root=root)
+    if artifact["ct"]["status"] != "computed":
+        raise ValueError("Ct requires at least one post-warmup block")
+    blocks = artifact["blocks"]
+    return SegmentedRunResult(
+        True,
+        artifact["checkpoints"][-1]["step"],
+        len(blocks),
+        sum(block["drag_samples"] for block in blocks),
+        artifact["ct"]["ct_friction"],
+        artifact["ct"]["ct_pressure"],
+        artifact["ct"]["ct_total"],
+    )
```

Limitations of the delegation patch: it closes F1–F4 (9/15 mutants) and inherits the artifact auditor's
numeric coercion laxness (F5); a companion hardening of `_finite`/`_integer` to reject bool/str (as in the
X243 gate) is required for the remaining 6. Applying it breaks the existing zero-accumulator test fixture
(F6), so the in-repo fixture must gain consistent checkpoint accumulators (a checkpoint at the sample gate
with zero accumulators plus block deltas recorded in the boundary checkpoints).

## Verification performed

- `PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x243_segmented_run_contract_audit.py --check` -> rc=0,
  `pass=true`, controls 3/3, legacy false accepts 15/15, strict rejects 15/15,
  prediction matched.
- `PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x243_test_segmented_run_contract_audit.py`
  -> 63 passed, 0 failed, 1 third-party deprecation warning.
- Existing suites `tests/test_suboff_d3q27_segmented_run.py`, `tests/test_suboff_d3q27_segmented_campaign.py`,
  `tests/test_suboff_campaign_artifact.py`: 40 passed, 0 failed (no production file changed).

## Independence limitations and checks not run

- Self-audit: the same lane wrote the fixtures, the reference gate and the repair proposal; independent
  verification by a different model family is pending.
- Not run: real segmented campaign on a solver, grid/time convergence, any physical C_T comparison against
  experiment, and evaluation of whether `ct_friction`/`ct_pressure` decomposition is physically meaningful
  on a voxel staircase geometry (the专项 only reports total force).
- No remote job, no GPU, 0 node-hours; total wall time for the campaign is a few seconds of container CPU.
