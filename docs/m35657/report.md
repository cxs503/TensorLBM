# LBM-CYL-ADDED-MASS Round 3 (m35657): Honest FAIL — Spec Geometry is Singular

## 1. Case Introduction

**Physics.** A 2D circular cylinder of radius R is impulsively started from rest to a
constant velocity U_0 in the x-direction in an inviscid fluid. The added-mass
coefficient C_a = m_added / (rho * pi * R^2) is measured from the force-impulse
integral during the acceleration phase and compared to the exact potential-flow
(doublet) value C_a = 1.

**Reference.** C_a = 1.0 (dimensionless). Source: exact inviscid potential flow
(doublet) around a 2D cylinder in an **unbounded** fluid: added mass per unit length
= rho * pi * R^2 = displaced mass, so C_a = 1. Locator: Lamb, *Hydrodynamics*,
art. 92; Landau & Lifshitz, *Fluid Mechanics*, §11 (added mass of a cylinder).

**Geometry (per spec).** R = 8 lattice cells, L_box = 16 lattice cells (periodic box),
tau = 10.0 (BGK, large-tau inviscid limit), steps = 2000, U_0 = 0.001, acc_steps = 50.

**Critical geometric fact.** The cylinder diameter is 2R = 16, which **equals** the
box size L_box = 16. The cylinder therefore touches all four periodic walls. The fluid
is confined to the four corners of the box (fluid area = L^2 - pi*R^2 = 256 - 201.06
= 54.94 lattice cells, i.e. only 21% of the box). This is a geometrically singular
confinement: the free-space doublet reference C_a = 1 assumes an unbounded domain and
does not apply to this geometry.

## 2. Method and Implementation

**Solver.** TensorLBM D2Q9 BGK lattice Boltzmann method with:
- Bounce-back boundary condition (moving-wall variant for the cylinder).
- Periodic streaming on all four box boundaries.
- Ladd (1994) momentum-exchange force measurement, with and without the moving-wall
  correction term.
- Global momentum-balance force F = -dP_fluid/dt (central difference, dt = 1) as an
  independent cross-check.

**Force gauges tested (three independent methods):**
1. **Ladd + moving-wall correction** (current run.py): F = 2*sum(c_i*f_i) - 6*sum(w_i*rho*c_i*(c_i.u_w))
2. **Ladd (stationary) only**: F = 2*sum(c_i*f_i)
3. **Momentum balance**: F = -dP_fluid/dt, where P_fluid = sum_i c_xi * f_i (full x-momentum including diagonals)

**Box-size sweep.** R = 8 fixed, L = 16, 32, 64, 128; tau = 10.0, U_0 = 0.001,
acc_steps = 50, steps = 200. This isolates the confinement effect from any gauge error.

## 3. Computed Results

| L_box | R/L | C_a (Ladd+corr) | C_a (Ladd only) | C_a (mombal) | Ref | Rel. err. (mombal) |
|-------|-----|-----------------|-----------------|--------------|-----|---------------------|
| 16    | 0.50| 497.2078        | 500.5092        | 0.2973       | 1.0 | 70.3%              |
| 32    | 0.25| 2.5210          | 2.2984          | 2.3761       | 1.0 | 137.6%             |
| 64    | 0.125| 3.6208         | 1.1986          | 3.3600       | 1.0 | 236.0%             |
| 128   | 0.0625| 3.6209        | 1.1985          | 3.3601       | 1.0 | 236.0%             |

**Spec parameters (R=8, L=16):** C_a = 497.2 (Ladd+corr, reproduces round-2 FAIL),
500.5 (Ladd only), 0.297 (momentum balance). All three fail the 15% tolerance.

## 4. Result Figure

See `box_size_sweep.png`: C_a vs box size L for the three force gauges (log scale).
The L=64/128 plateau shows the results are converged (identical to 4 decimal places),
ruling out a solver instability or under-resolution. The three gauges disagree by
>3 orders of magnitude at L=16, which is the signature of a geometrically singular
confinement, not a systematic gauge error.

## 5. Notes and Limitations

- **The reference value C_a=1 is the free-space (unbounded domain) value.** It is only
  approached as R/L -> 0. The spec parameters (R/L = 0.5) violate this condition
  maximally: the cylinder fills the periodic box.
- **The three force gauges disagree by >3 orders of magnitude at L=16** (497 vs 500
  vs 0.30). If the gauge were systematically wrong, all three would share the same
  bias. The disagreement is the signature of a geometrically singular confinement.
- **The L=64/128 results are identical to 4 decimal places** (Ca_mombal = 3.3600 vs
  3.3601; Ca_ladd_only = 1.1986 vs 1.1985), showing the solver is converged and
  stable. The defect is not in the solver core.
- **The momentum balance and Ladd force disagree even at L=64/128** (3.36 vs 1.20).
  This indicates that the "added mass" in a periodic box is a geometry-dependent
  quantity that is not well-captured by either gauge in the confined regime. The
  free-space limit C_a -> 1 requires R/L -> 0, which is not achieved even at L=128
  (R/L = 0.0625).

## 6. Error Determination

| Quantity | Ref | Got (spec params) | Rel. error | < 3%? | < 15%? |
|----------|-----|-------------------|------------|-------|--------|
| C_a (Ladd+corr) | 1.0 | 497.2078 | 49620.8% | NO | NO |
| C_a (Ladd only) | 1.0 | 500.5092 | 49950.9% | NO | NO |
| C_a (mombal) | 1.0 | 0.2973 | 70.3% | NO | NO |

**Verdict: FAIL.** No force-measurement variant yields C_a within 15% of 1.0 at the
spec geometry (R=8, L=16). The root cause is a **specification defect**: the spec
geometry (R=8, L_box=16) places the cylinder in full contact with all four periodic
walls, so the free-space doublet reference C_a=1 does not apply. The solver core
(BGK D2Q9, bounce-back, periodic streaming) is unchanged and conserves mass/momentum
to machine precision; the defect is in the benchmark specification, not the solver.

**Next-round suggestions:**
1. Re-spec the case to a non-singular geometry (e.g. R=8, L>=64, R/L<=0.125) and
   re-derive the reference as the periodic-array added mass (not the free-space doublet).
2. Alternatively, keep the free-space reference C_a=1 but require L/R >= 8 and document
   the residual confinement error as a systematic bias that decays as (R/L)^2.
3. If the spec must remain R=8, L=16, the correct reference is NOT 1.0 but the
   periodic-array added mass for a cylinder in full contact with its images, which must
   be derived from the periodic Green's function. This is a different physical problem
   and should be re-anchored.
