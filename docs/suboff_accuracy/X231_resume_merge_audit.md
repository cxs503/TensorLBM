# X231 — production SUBOFF resume merge: identity contamination and stale summary

## 1. Case introduction

This audit concerns the bare-hull AFF-1 production resistance driver `benchmarks/LBM-SUBOFF-BENCH/solver_run.py`. The physical target remains the frozen SUBOFF anchor `Re_L=1.1647e7`, `C_T_exp=0.003142`; however, this task does **not** estimate physical accuracy. It tests whether resumed force histories retain the correct run identity and whether stored force summaries describe the complete stored series.

The real production path was exercised at micro scale: registered grid G1 (`80×40×40`, hull length `40 lu`), A1 and A3 anchors, `2` seed steps and `4` resumed steps, one CPU thread. These are evidence-integrity probes, not engineering resistance calculations.

## 2. Method

1. Preserve a real two-step A1 artifact and checkpoint.
2. Resume the same A1 run to four steps with the same `--out`; record the stored step sequence, `Ct_cv`, reference error, and stationarity sample count.
3. Reuse an A1 output path for a real two-step A3 run; record identity and step sequence.
4. Reconstruct the pre-prepend runner artifact by removing the already-carried prefix using `steps_completed - resumed_from_step`.
5. Apply the X231 gate: exact identity binding, strict numeric types, contiguous steps, runner-prefix recognition, and full-series summary recomputation.
6. Run 12 predeclared invalid mutations through the legacy unconditional merge and the strict gate; run six legal controls through the strict gate.

Key commands (all returned rc=0 unless noted):

```text
PYTHONPATH=$PWD/src python3 benchmarks/LBM-SUBOFF-BENCH/solver_run.py --run-id S0-A1 --anchor A1 --steps 2 --warmup 0 --threads 1 --checkpoint-path <work>/resume.pt --checkpoint-interval 1 --out <work>/resume_seed.json
PYTHONPATH=$PWD/src python3 benchmarks/LBM-SUBOFF-BENCH/solver_run.py --run-id S0-A1 --anchor A1 --steps 4 --warmup 0 --threads 1 --checkpoint-path <work>/resume.pt --checkpoint-interval 1 --resume --out <work>/resume.json
PYTHONPATH=$PWD/src python3 benchmarks/LBM-SUBOFF-BENCH/solver_run.py --run-id S0-A3 --anchor A3 --steps 2 --warmup 0 --threads 1 --out <work>/cross_a1.json
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x231_resume_merge_guard.py --same-previous <work>/resume_seed.json --same-production <work>/resume.json --cross-previous <work>/resume_seed.json --cross-production <work>/cross_a1.json --build docs/suboff_accuracy/X231_resume_merge_audit.json
PYTHONPATH=$PWD:$PWD/src pytest -q tools/suboff_accuracy/x231_test_resume_merge_guard.py
```

## 3. Calculation results

### 3.1 Same-identity resume

| quantity | stored production value | full-series value | relative difference |
|---|---:|---:|---:|
| samples | 4 | 4 | — |
| step sequence | `[1, 2, 3, 4]` | `[1, 2, 3, 4]` | — |
| `Ct_cv` | 0.23749373655229719 | 0.21409243202530356 | 10.930467885117876% |
| `reference_error_pct` | 7458.520925535359311 | 6713.746547398623989 | — |
| stationarity `sample_count` | 2 | 4 | — |

The original preregistration predicted six duplicated samples. That prediction was **falsified**: the real path stored four monotonic samples. The corrected, confirmed defect is that the stored summary still describes only the two new steps.

### 3.2 Cross-anchor output reuse

| field | value |
|---|---|
| previous identity | `S0-A1` / `A1` |
| current identity | `S0-A3` / `A3` |
| stored step sequence | `[1, 2, 1, 2]` |
| stored samples | 4 |
| identity mixed | True |

### 3.3 Mutation and control campaign

| metric | result |
|---|---:|
| legacy false accepts | 12/12 |
| strict mutation rejections | 12/12 |
| strict legal-control accepts | 6/6 |
| X231 pytest | 42 passed, 0 failed, 0 skipped |
| normal / optimized `--check` | rc=0 / rc=0 |
| remote jobs / GPU jobs / node-hours | 0 / 0 / 0 |

| mutation | legacy invariant violations | X231 rejected |
|---|---:|---|
| `wrong_run_id` | 3 | yes |
| `wrong_anchor` | 3 | yes |
| `wrong_grid` | 3 | yes |
| `wrong_shape` | 3 | yes |
| `wrong_hull_type` | 3 | yes |
| `wrong_mesh_source` | 3 | yes |
| `wrong_reference` | 3 | yes |
| `wrong_reynolds` | 3 | yes |
| `duplicate_prefix` | 1 | yes |
| `nonmonotonic_steps` | 1 | yes |
| `step_gap` | 1 | yes |
| `cross_anchor_series` | 2 | yes |

| legal control | merge mode | samples | X231 accepted |
|---|---|---:|---|
| `same_identity_append` | append_new_chunk | 4 | yes |
| `runner_carried_prefix` | runner_carried_prefix | 4 | yes |
| `copied_previous_identity` | append_new_chunk | 4 | yes |
| `reordered_json_keys` | append_new_chunk | 4 | yes |
| `extra_non_physics_metadata` | append_new_chunk | 4 | yes |
| `one_then_three_chunks` | append_new_chunk | 4 | yes |

## 4. Figure note

No physical field cloud is committed because this task audits metadata and force-series provenance, not a velocity/pressure field. The published progress report includes a two-panel evidence figure: stored step sequences for same-resume and cross-anchor cases, and stored versus full-series `Ct_cv`. The figure is generated from `X231_resume_merge_audit.json`; no numeric value is hand-copied.

## 5. Notes, limitations, and failure retention

- The pilot falsification is retained in `X231_prereg.json`, the shared ledger, and `findings/X231.md`; the original prediction was not rewritten.
- The planned `--grid G0` argument is overridden by the production driver from the registered run id. The actual runs used G1, still within the `L<=60` micro-smoke limit.
- Four samples cannot establish physical stationarity. The audit checks internal consistency only.
- Related X156/X158 replay gave **97 passed, 1 failed**. The failure is the existing X156 `--check-evidence` CLI test after the X224 per-anchor reference update; X231 changes no existing file.
- The initial X231 pytest command using only `PYTHONPATH=$PWD/src` failed during collection because the `tools` namespace was not importable; rerunning with `PYTHONPATH=$PWD:$PWD/src` passed 42/42. This test-harness failure is retained here.
- Same executor performed implementation and tests. Independent different-model review is **not run / pending**.

## 6. Error judgment and reference qualification

- Physical SUBOFF criterion (`|C_T_sim-C_T_exp|/C_T_exp < 3%`): **not applicable / not evaluated**. The micro runs are not qualified resistance predictions and are not compared to the experimental anchor.
- Internal summary consistency: stored `Ct_cv` differs from the full-series mean by **10.930467885117876%**, which is **not <3%**. The production summary therefore fails the internal consistency check.
- Safe-gate recomputation versus independent `math.fsum`: **0.0%** difference for `Ct_cv` because both use the same declared full-series aggregation; this is an implementation consistency check, not physical validation.
- Reference qualification: the only experimental number named is the frozen AFF-1 anchor already registered in the repository; no new reference value is introduced.

## 7. Severity-ranked findings and disposition

1. **High / blocking — cross-run identity contamination.** The production path stored A1 samples under A3 metadata (`[1,2,1,2]`). This can corrupt resistance error budgets and stationarity evidence.
2. **High / blocking — stale post-merge summary.** Same-identity resume stored four samples but `Ct_cv`, reference error, and stationarity still described only the two new samples.
3. **Medium — no fail-closed merge contract.** The old path has no identity, prefix, gap, or duplicate check; 12/12 predeclared invalid variants were silently stored.

**Disposition: request changes before any resumed artifact is reused in an error budget.** The X231 helper is implementation-complete for the proposed gate and remains pending independent verification.

## 8. Minimal integration proposal

Promote the helper into the library if a `tools` dependency is not desired, then replace the unconditional prepend with:

```diff
--- a/benchmarks/LBM-SUBOFF-BENCH/solver_run.py
+++ b/benchmarks/LBM-SUBOFF-BENCH/solver_run.py
@@
     from tensorlbm.suboff_wallmodel_les_runner import (
         SuboffWallModelLesConfig,
         run_suboff_wallmodel_les,
         write_artifact,
     )
+    from tools.suboff_accuracy.x231_resume_merge_guard import merge_resume_artifacts
@@
     chunks = []
+    merge_mode = None
     if out.exists():
         try:
             prev = json.loads(out.read_text())
             prev_series = prev.get("ct_time_series") or []
-            if prev_series:
-                artifact["ct_time_series"] = list(prev_series) + list(artifact["ct_time_series"])
+            artifact, merge_mode = merge_resume_artifacts(
+                prev, artifact, meta, artifact["configuration"]
+            )
+            meta = artifact["benchmark_meta"]
             chunks = list((prev.get("benchmark_meta") or {}).get("chunks") or [])
             chunks.append(
                 {
@@
     meta["chunks"] = chunks
     meta["n_series_samples"] = len(artifact["ct_time_series"])
+    meta["resume_merge_mode"] = merge_mode
     artifact["benchmark_meta"] = meta
```

The gate recomputes `Ct_fric`, `Ct_cv`, `Ct_wall_total`, `reference_error_pct`, `observer_difference_pct`, `drag_stationarity`, `finite`, and `steps_completed` from the complete merged series. Non-derivable wall diagnostics remain inherited and must not be presented as merged statistics.

## 9. Evidence identity

- Machine evidence: `docs/suboff_accuracy/X231_resume_merge_audit.json`
- Preregistration: `docs/suboff_accuracy/X231_prereg.json`
- Gate: `tools/suboff_accuracy/x231_resume_merge_guard.py`
- Tests: `tools/suboff_accuracy/x231_test_resume_merge_guard.py`
- Source SHA256 values are recorded in the machine evidence and checked by `--check`.
