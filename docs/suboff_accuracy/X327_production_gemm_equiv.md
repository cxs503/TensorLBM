# X327 — production-configuration GEMM-vs-eager equivalence measurement

**Lane**: X327 · **Kind**: hypothesis (production-config GEMM equivalence, X323 follow-up)
**Date**: 2027-01-01T03:10Z · **Status**: measured, pending independent review

## Context

X323 (m37709) audited the X316 GEMM-vs-eager equivalence evidence and found it covers only
the pure periodic chain (2 of the 8 production operators: collision + periodic streaming).
The 6 un-covered operators are the production soft-geometry chain: soft NoDynamics mix,
free-slip lateral walls, equilibrium inlet, copy outlet, probe, soft bounce-back.

This lane closes the gap: it runs the **full production SUBOFF soft-geometry chain** through
both `differentiable_step` (eager) and `differentiable_step_gemm` (GEMM) and measures the
max relative field / probe-force / drag-coefficient difference.

## Method

- Grid: `SuboffGrid.big(L=12)` → 72 × 25 × 25 cells (hull centred at `cx = 2L`).
- Physics: `Re = 1000`, `u_in = 0.06`, `tau = 0.5 + 3 u_in L / Re = 0.50216`, D3Q19 BGK.
- Geometry: `SuboffAdGeometry` (soft hull, `epsilon = 0.5`, SDF → sigmoid weight).
- Closures: `InletSpec(equilibrium)`, `OutletSpec(copy)`, `WallSpec(free-slip)` — the
  production SUBOFF closures.
- Initial field: `initial_field` (rest), `checkpoint = False`.
- Solver A (GEMM): `suboff_bare_hull_rollout(..., solver="gemm")` →
  `differentiable_step_gemm(weight=w, form="split", backward_precision="float64")`.
- Solver B (eager): `suboff_bare_hull_rollout(..., solver="eager")` →
  `differentiable_step(soft=geom)`.
- Comparison: max relative difference of the final state `f`, the last probe force
  (`obstacle_force(probe, 1 - w)`), and the window-mean drag coefficient
  (`suboff_drag_loss`).

## Results (fp64, L=12, 50 steps)

| quantity | value | gate (≤1e-6) |
|---|---|---|
| field max rel diff | 1.176e-14 | PASS |
| probe force rel diff | 7.169e-15 | PASS |
| drag coef rel diff | 2.413e-15 | PASS |
| cd_gemm | 7.363095725079263 | — |
| cd_eager | 7.363095725079281 | — |
| t_gemm | 6.66 s | — |
| t_eager | 38.68 s | — |

## Results (fp32, L=12, 50 steps, informational)

| quantity | value | gate (≤1e-6) |
|---|---|---|
| field max rel diff | 5.691e-06 | FAIL (informational) |
| probe force rel diff | 3.849e-06 | FAIL (informational) |
| drag coef rel diff | 1.295e-07 | PASS |

The fp32 field difference (5.69e-06) is consistent with the X316 periodic-chain bound
(~5e-7/step → ~6e-6 after 50 steps): fp32 rounding accumulates across the production
chain at the same rate as the periodic chain.  The fp64 result is the equivalence claim.

## Verdict

- **fp64 production-config GEMM-vs-eager equivalence: PASS** (all three gates ≤1e-6,
  measured at 1e-14 — three orders of magnitude inside the gate).
- The production soft-geometry chain (all 8 operators) is GEMM-vs-eager equivalent at
  fp64 to ~1e-14, matching the X316 periodic-chain bound (2.18e-14).
- fp32 is NOT equivalent at the 1e-6 gate (5.69e-06 field diff) — consistent with the
  documented fp32 rounding budget; fp32 production runs must not be used for
  sub-1e-6-equivalence claims.

## Files

- `tools/suboff_accuracy/x327_production_gemm_equiv.py` (measurement tool)
- `tools/suboff_accuracy/x327_test_production_gemm_equiv.py` (7 tests, all pass)
- `docs/suboff_accuracy/X327_production_gemm_equiv.json` (evidence, zero hand-copy)

## Limits

- Container-only (L=12, 50 steps); no remote job, no GPU, no C_T vs experiment claim.
- The measurement is at the operator level (field/force/drag equivalence), not a
  physical C_T accuracy claim.
- 待独立复核 (development agent does not approve its own work).
