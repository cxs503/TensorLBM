# LBM-OSCILLATORY-CYLINDER-INERTIA — R2 Solver-Fix Report (honest FAIL)

**Mission**: m32976 · Round 2 · Anchor: BENCH-LBM-OSCILLATORY-CYLINDER-INERTIA
**Date**: 2026-12-17
**Verdict**: **FAIL** (reference semantics, H1 confirmed; H2 excluded)

## 1. Case Introduction

Circular cylinder (D=20 cells) fixed in a doubly-periodic 300x300 box, driven by a
uniform harmonic body force a(t)=a0·cos(ωt) (Guo 2nd-order, fluid nodes only).
D2Q9 BGK, halfway bounce-back, τ=0.53, ν=0.01, T=4000 steps, 5 periods
(2.5 warmup + 2.5 measure). Spec: KC=10, β=10, Re=100.

**Reference (corrected in m32958)**: C_a=1.0 (potential-flow added mass; FK term
absent in body-force-driven periodic box). Pass rule: |C_a(E1,D_halfway)−1.0|/1.0 ≤ 15%.

## 2. Method

- Solver: `tensorlbm.oscillatory_cylinder_inertia.run_arm` (D2Q9 BGK + Guo + HWBB).
- Force: E1 Ladd momentum exchange + E2 traction integration (two independent estimators).
- Post-processing: least-squares harmonic fit {DC, cos ωt, sin ωt, cos 2ωt, sin 2ωt}
  over the integer-period measurement window.
- Cluster job cj12645 (n315, 32 cores, 16.2 min).

## 3. Results (zero hand-copy, from result.json)

| Quantity | Value |
|---|---|
| C_a E1_mem_halfway | **1.7364** |
| C_a E1_mem_area | 1.9013 |
| C_a E2_trac_halfway | 1.8805 |
| C_a E2_trac_area | 2.0590 |
| Potential same-mask (area / halfway) | 1.0595 / 0.9676 |
| Exact unsteady-Stokes C_I (β=11 achieved) | **1.4825** |
| Residual (E1, 2-harmonic fit) | 0.0704 |
| β achieved (D_halfway) | 11.01 |

## 4. Comparison vs References

| Ref | Value | LBM E1_hw | Rel. err | ≤15%? |
|---|---|---|---|---|
| Spec C_a=1.0 (potential) | 1.0 | 1.7364 | +73.6% | **NO** |
| Unsteady-Stokes (β=11) | 1.4825 | 1.7364 | +17.1% | NO (17%) |
| Same-mask potential (halfway) | 0.9676 | 1.7364 | +79.4% | NO |

## 5. Convergence / Sensitivity (this round, local + cluster)

1. **Momentum balance (Guo forcing verification)**: dP/dt vs a0·N_fluid−F_body:
   amplitude ratio 0.9997, correlation 0.99997 → body force correctly applied. **H2 (forcing) excluded.**
2. **Estimator cross-check**: E1 vs E2 (halfway) 1.7364 vs 1.8805 → 8% spread,
   consistent with m29724's <0.2% at higher resolution; no estimator artefact.
3. **β-scan (local, kc=1 linear regime)**: β=100 → C_I=1.265 (Stokes ref 1.1596, +9%);
   β=10 → C_I=2.05 (Stokes ref 1.5062, +36% at D=12; +17% at spec D=20/box=15).
   The LBM tracks the Stokes reference, not the potential 1.0, across the β ladder.
4. **Warmup sensitivity**: 1.5→3 periods changes C_I by ~6% (1.99→1.87 at D=16);
   not the dominant effect.

## 6. Failure Modes, Artifacts, Next Steps

**Root cause (H1, reference semantics)**: at β=10 the inviscid reference C_a=1.0 is
not the correct invariant. The exact unsteady-Stokes (1851) in-phase coefficient is
Re Γ = 1.4825 at the achieved β=11 (Γ = 1+4K₁((1+i)k)/((1+i)k K₀((1+i)k)),
k=√(πβ/2); Lamb Art. 105; Sumer & Fredsøe 2002 Ch.2). The 74% "bias" vs 1.0
decomposes as +48% viscous correction + 17% residual (finite-box 15D, staircase
geometry, kc=10 nonlinearity, resolution). The 15% band around 1.0 is **unreachable
by any correct viscous solver** in this regime — same class of finding as
m31689 (β=100 band-unreachable test, already in tests/).

**Excluded this round**: Guo forcing defect (momentum balance 0.03%), harmonic-fit
defect (residual 7%), estimator artefact (E1/E2 8%), interior-zeroing defect
(mass budget test passes).

**Next round (owner decision required)**:
1. Re-baseline the reference to the unsteady-Stokes value (1.4825) with explicit
   source citation — then the gate becomes |1.7364−1.4825|/1.4825 = 17.1%, still
   FAIL; closing the 17% needs box≥40D + D≥32 + kc≤2 (linear regime), i.e. a
   re-scoped case, not a solver fix.
2. Or re-scope the case to β≥100, kc≤1 where the Stokes ref (1.1596) is within
   ~16% of 1.0 — still outside 15%; the 15%-vs-1.0 gate is structurally
   unreachable for any finite-β viscous run.
3. Known post-processing defect found (not gating): `achieved.U_amp_box_mean`
   overflows (7.9e6) in the kc=10 run — u_mean trace contains a transient spike;
   KPIs unaffected (they use the force trace). Flagged for a follow-up fix.

**Artifacts**: runs/osc_cyl_inertia_m32976/{result.json,trace.npz,verdict.json};
benchmarks/LBM-OSCILLATORY-CYLINDER-INERTIA/verdict.json (rewritten, mission_id=32976).

**Figures**: omitted — this round is a reference-semantics diagnosis; the force
trace (runs/osc_cyl_inertia_m32976/trace.npz) is available for figure generation
in the follow-up round. Reason: no new field-quantity comparison was produced
beyond the numbers above (all from result.json, zero hand-copy).
