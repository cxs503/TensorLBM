# X156 - S0-A5 chunk-merge summary provenance audit

## Scope

Read-only reconstruction of the archived S0-A5 force history and the benchmark merge path. No solver step, remote job, or physical accuracy claim is made.

## Reproduction

| quantity | stored / reproduced value | matching window |
|---|---:|---|
| `Ct_cv` | 0.035875263147258175 | block_4, trailing_300 |
| `Ct_fric` | 0.0025314065641701983 | block_3 |
| `Ct_wall_total` | 0.011725705027283061 | block_3 |
| `reference_error_pct` | 2506.030465213586 | block_3 |
| error implied by stored `Ct_cv` | 878.32732880442256 | n/a |
| full-series `Ct_cv` | 0.096480054183631078 | full_series |
| post-warmup `Ct_cv` | 0.065719200153320195 | post_warmup |

The stored result is field-wise mixed: `Ct_cv` comes from the final 300-step block, while `Ct_fric`, `Ct_wall_total`, `reference_error_pct`, stationarity, and `steps_completed` come from block 3. The recorded error therefore does not correspond to the recorded `Ct_cv`.

## Root cause

The solver computes its summary before returning (`src/tensorlbm/suboff_wallmodel_les_runner.py:524`). The driver later appends the previous series (`benchmarks/LBM-SUBOFF-BENCH/solver_run.py:258`) but does not recompute the result. The archived S0-A5 artifact also contains a manual merge, which mixed fields from blocks 3 and 4.

## Repair proposal

After any series merge, recompute `Ct_fric`, `Ct_cv`, `Ct_wall_total`, `reference_error_pct`, `observer_difference_pct`, `drag_stationarity`, `finite`, and `steps_completed` from the merged series; set `configuration.steps` and `benchmark_meta.steps` to the final step. Preserve non-derivable wall diagnostics and mark them as inherited rather than silently treating them as merged summaries.

The in-memory repaired artifact has `Ct_cv=0.096480054183631078`, `reference_error_pct=2531.0350200063012`, `steps_completed=1200`, and `stationarity.sample_count=1200`. Maximum relative difference versus independent recomputation is 0.000e+00.

The independent benchmark post-warmup value remains `0.065719200153320195`; repairing artifact provenance does not change the already recomputed benchmark primary value.

## Minimal repair diff

```diff
--- a/src/tensorlbm/suboff_wallmodel_les_runner.py
+++ b/src/tensorlbm/suboff_wallmodel_les_runner.py
@@ -76,6 +76,7 @@
     "SuboffWallModelLesConfig",
     "analytic_bare_hull_area",
     "run_suboff_wallmodel_les",
+    "recompute_merged_artifact_summary",
     "write_artifact",
 ]
 
@@ -665,6 +666,57 @@
     }
 
 
+def recompute_merged_artifact_summary(artifact: dict[str, Any]) -> dict[str, Any]:
+    """Recompute result summaries after force series from resumed chunks are merged."""
+    series = artifact.get("ct_time_series") or []
+    if not series:
+        raise ValueError("cannot recompute a merged summary without force samples")
+    steps = [row.get("step") for row in series]
+    if any(isinstance(step, bool) or not isinstance(step, int) for step in steps):
+        raise ValueError("force-sample steps must be integers")
+    if steps != list(range(1, steps[-1] + 1)):
+        raise ValueError("merged force-sample steps must be contiguous from 1")
+    result = artifact["result"]
+    if result.get("diverged_at_step") is not None:
+        raise ValueError("cannot recompute a merged summary for a diverged run")
+    for key in ("ct_cv", "ct_fric", "ct_wall_total"):
+        values = [float(row[key]) for row in series]
+        if not all(math.isfinite(value) for value in values):
+            raise ValueError(f"non-finite force sample in {key}")
+    ct_ref = float(result["ct_reference"])
+    if not math.isfinite(ct_ref) or ct_ref <= 0.0:
+        raise ValueError("ct_reference must be positive and finite")
+    means = {
+        key: sum(float(row[key]) for row in series) / len(series)
+        for key in ("ct_cv", "ct_fric", "ct_wall_total")
+    }
+    stationarity = assess_force_stationarity(
+        [float(row["ct_cv"]) for row in series],
+        block_size=max(1, len(series) // 8),
+    )
+    result.update(
+        {
+            "Ct_fric": means["ct_fric"],
+            "Ct_cv": means["ct_cv"],
+            "Ct_wall_total": means["ct_wall_total"],
+            "reference_error_pct": abs(means["ct_cv"] - ct_ref) / ct_ref * 100.0,
+            "observer_difference_pct": (
+                abs(means["ct_cv"] - means["ct_wall_total"])
+                / max(abs(means["ct_cv"]), 1.0e-30)
+                * 100.0
+            ),
+            "drag_stationarity": stationarity.to_dict(),
+            "finite": True,
+            "steps_completed": steps[-1],
+        }
+    )
+    artifact.setdefault("configuration", {})["steps"] = steps[-1]
+    meta = artifact.setdefault("benchmark_meta", {})
+    meta["steps"] = steps[-1]
+    meta["n_series_samples"] = len(series)
+    return artifact
+
+
 def write_artifact(artifact: dict[str, Any], path: str | Path) -> None:
     """Write the artifact as a JSON file."""
     p = Path(path)
--- a/benchmarks/LBM-SUBOFF-BENCH/solver_run.py
+++ b/benchmarks/LBM-SUBOFF-BENCH/solver_run.py
@@ -165,6 +165,7 @@
 
     from tensorlbm.suboff_wallmodel_les_runner import (
         SuboffWallModelLesConfig,
+        recompute_merged_artifact_summary,
         run_suboff_wallmodel_les,
         write_artifact,
     )
@@ -269,6 +270,7 @@
     meta["chunks"] = chunks
     meta["n_series_samples"] = len(artifact["ct_time_series"])
     artifact["benchmark_meta"] = meta
+    artifact = recompute_merged_artifact_summary(artifact)
     if field_slice is not None:
         artifact["field_slice"] = field_slice
```

## Severity-ranked findings

1. **High / blocking:** stored `Ct_cv` and `reference_error_pct` have different block provenance.
2. **High / blocking:** stationarity and step count describe block 3 while the series contains 1200 steps.
3. **Medium:** the production merge path permits stale summaries after append and does not validate run identity or step continuity.

## Checks and limits

- Original artifact violations and repaired-artifact violations are recorded in the JSON evidence.
- Targeted and related regression: **118 passed**, 0 failed, 0 skipped; pytest rc=0.
- Real-defect `--check` rc=1 (expected 1); `--check-evidence` rc=0.
- No solver run, grid study, remote compute, stationarity-based physical acceptance, or experimental error judgment was performed.
- Same-executor review; independent review remains pending.
- Disposition: **request changes** before the archived summary is reused in an error budget.
