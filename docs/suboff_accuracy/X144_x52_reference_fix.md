# X144 findings — X52 reference-defect minimal repair proposal (Q6 ticket, kind: audit, target: X52)

## 2026-12-30T04:52:00Z — preregistered static audit complete

- Lane X144 registered (`kind: audit`, `target: X52`) before any repository change; prereg
  `prereg/X144.json` written before execution; original predictions not rewritten.
- Scope: read-only artifact/source census plus deterministic recomputation; **0 solver steps,
  0 remote jobs, 0 node-hours**.

### Defect (re-verified live on current main)

`src/tensorlbm/suboff_wallmodel_les_runner.py:181` declares
`SuboffWallModelLesConfig.ct_reference: float = 0.003667` (AFF-8 / full-configuration anchor 1,
`reference_source="refs_lock EFD anchor 1 (CFD Letters 2024 Table 3)"`).
`benchmarks/LBM-SUBOFF-BENCH/solver_run.py` constructs the config **without** passing
`ct_reference`, so every bare-hull artifact inherits the AFF-8 default and the runner's
`reference_error_pct` (runner line 538) is computed against the wrong reference.

### Evidence (all numbers from `X144_x52_reference_fix.json`, zero hand-copy)

| run_id | anchor | artifact ct_reference | repaired per-anchor reference | recorded err % | repaired err % (same stored Ct_cv) |
|---|---|---:|---:|---:|---:|
| S0-A1 | A1 | 0.003667 | 0.0031420662705313055 | 2031.175 | 2387.223 |
| S0-A3 | A3 | 0.003667 | 0.002991973287928694 | 1943.222 | 2404.199 |
| S0-A5 | A5 | 0.003667 | 0.002839277854784622 | 2506.030 | 1163.535 |
| S0-A1-G0 | A1 | 0.003667 | 0.0031420662705313055 | 2949.027 | 3458.417 |

- **4/4** bare-hull artifacts defective, all `defect_kind=aff8_default_inherited`.
- Repair derivation (identical to the benchmark's own `run.py` path P1,
  `RT/(0.5·rho·V²·WSA)` from the in-repo Table 14 registry + refs lock):
  max relative difference vs the benchmark's own per-run `CT_ref_S0` = **0.0** (bit-identical,
  ≤1e-12 gate).
- Reference bias of the inherited default: +16.7% (A1), +22.6% (A3), +29.1% (A5) — the
  benchmark's error metric is polluted for every artifact.
- Source-level defect present: the `SuboffWallModelLesConfig(` call in `solver_run.py` omits
  `ct_reference`; the minimal patch (below) applies to an in-memory copy and carries the repair;
  re-applying fails closed.
- Main anchor S0-A1: recorded `reference_error_pct` = |Ct_cv − 0.003667|/0.003667·100 exactly
  (rel 1e-9); the repaired error for the same stored Ct_cv is 2387.223% (correction > 5%).

### Minimal fix diff (new-file proposal; existing files untouched, merge path is the coordinator's call)

```diff
--- a/benchmarks/LBM-SUBOFF-BENCH/solver_run.py
+++ b/benchmarks/LBM-SUBOFF-BENCH/solver_run.py
@@ SuboffWallModelLesConfig constructor call @@
     cfg = SuboffWallModelLesConfig(
         nx=int(grid["nx"]),
         ny=int(grid["ny"]),
         nz=int(grid["nz"]),
         hull_length=float(grid["hull_length_lu"]),
         hull_type=case["hull_configuration"]["solver_hull_type"],
         mesh_source=case["hull_configuration"]["solver_mesh_source"],
+        # X144/X52 repair: the dataclass default ct_reference=0.003667 is the
+        # AFF-8 full-configuration anchor; the bare-hull benchmark must use the
+        # per-anchor Table 14 configuration-1 reference (zero hand-copy, same
+        # derivation as run.py path P1).
+        ct_reference=repaired_ct_reference(
+            case["hull_configuration"]["solver_hull_type"],
+            float(
+                next(a for a in case["anchors"] if a["id"] == args.anchor)["speed_kn"]
+            ),
+            refs,
+        ),
         reynolds=re_anchor,
         resolved_reynolds=resolved_re,
```

(`repaired_ct_reference` is provided by `tools/suboff_accuracy/x144_x52_reference_fix.py`;
the merge path may inline it or move it into the benchmark package.)

### Verification

- `PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x144_test_x52_reference_fix.py`:
  **25 passed, 0 failed, 0 skipped** (1 third-party deprecation warning).
- `PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x144_x52_reference_fix.py --check`:
  **PASS**, exit 0 (4/4 defective; max rel diff 0.0; source defect present; patch carries repair).
- Counterexample coverage: 4/4 artifact defect; 14 invalid-input categories rejected
  (unknown/empty/None/non-string hull_type; negative/zero/NaN/inf/string speed; speed absent
  from Table 14; empty/None refs; negative rho; zero WSA); patch idempotency fail-closed.

### Recorded observation (separate provenance issue, NOT repaired here)

For the chunked S0-A5 run the stored `result.Ct_cv` (0.035875263147258175) does not reproduce
the recorded `reference_error_pct` (2506.030) under either reference (implied 878.327 from the
stored Ct_cv): the stored Ct_cv and the runner's in-memory summary series disagree. This is a
distinct chunked-run provenance defect and is flagged for a future ticket; it does not affect
the X52 reference defect or this repair.

### Limits and disposition

- No physical C_T accuracy, grid-convergence, or field-solution claim; no solver steps.
- The repair changes the *reference* of the benchmark's error metric, not the simulated force;
  all four runs remain far outside the 5%/3% gates (repaired errors 1163–3458%).
- Conclusion phrasing: deviation + reference-qualification only; **pending independent review**
  (the executor does not self-approve).
