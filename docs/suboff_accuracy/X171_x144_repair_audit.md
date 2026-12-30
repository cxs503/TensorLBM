# X171 — adversarial executability audit of the X144 reference repair

## Scope and method

This audit challenges the X144 proposal for the X52 AFF-8/AFF-1 reference defect. It applies the proposal to the real benchmark driver in memory, compiles it, counts AST bindings for the introduced symbol, and executes the extracted constructor call. A one-line self-contained alternative is then executed for A1/A3/A5 and compared with an independent Table 14 recomputation and `results.json`.

No solver steps or remote jobs were used. Statistical stationarity is not applicable because this task audits reference normalization, not a simulated C_T.

## Findings

1. **High / blocking — X144 patch is not executable.** It compiles, but constructor execution raises `NameError: name 'repaired_ct_reference' is not defined`. The patched source contains **0** imports or definitions for `repaired_ct_reference`.
2. **High / blocking — X144's string test has a false-positive invariant.** The test only checks that `ct_reference=repaired_ct_reference(` is present; that condition is **true** even though execution fails.
3. **Medium / provenance — the underlying X52 defect remains live.** All four bare-hull artifacts carry `ct_reference=0.003667`, the AFF-8 default, rather than the per-anchor AFF-1 reference.

## Corrected one-line proposal

The driver already obtains `v_ms` and `rt_n` from `anchor_speed_mps(...)` and loads `rho`/`wsa` from the reference lock before constructing the config. Therefore the repair needs no new helper or import:

```diff
--- a/benchmarks/LBM-SUBOFF-BENCH/solver_run.py
+++ b/benchmarks/LBM-SUBOFF-BENCH/solver_run.py
@@ -180,6 +180,7 @@
         hull_length=float(grid["hull_length_lu"]),
         hull_type=case["hull_configuration"]["solver_hull_type"],
         mesh_source=case["hull_configuration"]["solver_mesh_source"],
+        ct_reference=rt_n / (0.5 * rho * v_ms * v_ms * wsa),
         reynolds=re_anchor,
         resolved_reynolds=resolved_re,
         lattice_speed=float(cfg_case["lattice_speed"]),
```

## Numerical cross-check

| Anchor | Patched C_T | Independent C_T | results.json C_T | Relative difference |
|---|---:|---:|---:|---:|
| A1 | 0.0031420662705313055 | 0.0031420662705313055 | 0.0031420662705313055 | 0 |
| A3 | 0.0029919732879286941 | 0.0029919732879286941 | 0.0029919732879286941 | 0 |
| A5 | 0.0028392778547846219 | 0.0028392778547846219 | 0.0028392778547846219 | 0 |

The AFF-8 default is **16.706641%** above the correct A1 reference. This is a reference-selection bias, not a solver error.

## Checks and limitations

Automated checks: **10/10** pass.

- The constructor is exercised in isolation with a capture config; the full solver was not run.
- The corrected patch is documentation only and does not modify existing benchmark files.
- No physical C_T accuracy, convergence, or stationarity claim is made.
- Disposition: **request changes to X144**; use the self-contained one-line proposal instead.
