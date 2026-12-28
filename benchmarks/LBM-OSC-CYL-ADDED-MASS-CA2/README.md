# LBM-OSC-CYL-ADDED-MASS-CA2 — Circular-cylinder added-mass coefficient C_a vs exact ideal-fluid C_a=1

**Anchor**: `BENCH-LBM-OSC-CYL-ADDED-MASS-CA2` · **Code**: `LBM-OSC-CYL-ADDED-MASS-CA2` ·
**Verdict**: `PASS` (round 3, mission 32751) ·
**Status**: verified (independent review R3, mission 32780)

## ① Problem

A fixed circular cylinder in a **doubly-periodic D2Q9 box** is driven by a uniform
**harmonic body force** `a(t) = a0·cos(ωt)` (Guo 2nd-order source,
`tensorlbm.boussinesq.apply_guo_forcing`), with **halfway bounce-back** on the
cylinder.  The **in-phase (inertial) force coefficient** from a Morison
least-squares decomposition is the **added-mass coefficient C_a** in this
configuration: a body held fixed in a uniformly body-forced periodic fluid sees
**no ambient pressure gradient**, so the **Froude-Krylov term is absent** and the
invariant is `C_a` (not the Morison `C_M = 1 + C_a` used by CA1).

C_a is compared with the **exact inviscid potential-flow value**

```
C_a = m_a / (ρ·π·D²/4) = 1   (dimensionless, per unit length)
```

(Lamb 1932 *Hydrodynamics* art. 92; Landau & Lifshitz 1959 *Fluid Mechanics* §11 —
added mass of a circular cylinder = mass of displaced fluid, `m_a = ρ·π·D²/4`).

### Parameter table

| Parameter | Value |
|---|---|
| Lattice / collision / precision | D2Q9 BGK, float64 |
| Drive / boundary | Guo 2nd-order harmonic body force / halfway bounce-back |
| KC (Keulegan–Carpenter, spec-fixed) | 1.0 |
| u0 (nominal velocity amplitude, R3) | 0.02 (Ma = 0.0346) |
| β = D²/(νT) (Stokes number, R3) | 400.0 |
| Box | doubly-periodic, box = 8D (low blockage; the ideal-fluid C_a=1 reference assumes unbounded flow, periodic-image correction O((R/L)^2); the same-mask potential value used in the bias budget carries the same box) |
| Resolution ladder | D = 16, 24, 32 lattice cells |
| Periods | 4.5 total (1.5 transient discarded + 3.0 measured, integer periods for orthogonal harmonics) for Morison least-squares decomposition |
| Force read | E2 = Ladd momentum exchange (primary) + E1 = fluid momentum budget (cross-check) |
| Pass rule (predeclared) | `|C_a(E2, D_halfway) - 1.00| / 1.00 <= 15% at the finest resolution AND >=2 of 3 pass` |

## ② Method

1. **Run the predeclared 3-resolution ladder** `D = 16 / 24 / 32` at `KC=1`,
   `box=8D`, `u0=0.02`, `β=400` via `tensorlbm.oscillatory_cylinder_inertia.run_arm`
   (4.5 periods: 1.5 transient discarded + 3.0 integer-period fit window).
2. **C_a by Morison least-squares** on the **E2 Ladd momentum-exchange** trace
   `F_mem` with the *measured* box-mean `U(t)` (2-harmonic fit, analytic
   derivative): `F = C_a·ρ·V·dU/dt + ½·C_D·ρ·D·U|U|`.
3. **E1 fluid-momentum-budget** `F = Σ_fluid a(t) − dP/dt` reported as an
   independent cross-check (same in-phase coefficient).
4. **Four-way analytic reference cross-check** (before any verdict):
   same-mask potential `C_a = 0.9593` (D_halfway) / `1.0137` (D_area),
   exact unsteady-Stokes `C_I = 1.0798` at `β=400`,
   acoustic (finite-Ma) factor `K(z) = 1.0276` at `z = 0.1088`,
   Froude-Krylov decomposition (FK term absent → measured in-phase coefficient IS C_a).
5. **Verdict** by the predeclared pass rule; `verdict.json` + schema-compliant
   `result.json` written by `run.py`.

## ③ Reference values (with provenance)

| Quantity | Value | Unit | Source |
|---|---|---|---|
| C_a (added-mass coefficient, circular cylinder, ideal fluid) | 1.0 | dimensionless | Lamb (1932) *Hydrodynamics* art. 92; Landau-Lifshitz (1959) *Fluid Mechanics* §11 — exact inviscid potential-flow result, `m_a=ρ·π·D²/4` per unit length |
| C_M (Morison inertia coefficient = 1 + C_a) | 2.0 | dimensionless | Morison et al. (1950) U.S. Navy Hydrodynamics Laboratory Report 1105; Sarpkaya (1986) *J. Fluids Struct.* 1(1):1–25 — secondary cross-check |

**Tolerance**: `rel_tol = 0.15` on `|C_a(E2, D_halfway) − 1| / 1` at the finest
resolution (predeclared, unchanged across rounds).

## ④ ref vs got (comparison table)

| Resolution | C_a (E2, D_halfway) | C_a (E1, D_halfway) | C_a (E2, D_area) | rel err E2/D_halfway | ≤15%? |
|---|---|---|---|---|---|
| res16 | 1.1024 | 1.1020 | 1.2296 | +10.24% | ✓ |
| res24 | 1.1097 | 1.1094 | 1.1939 | +10.97% | ✓ |
| res32 | 1.1027 | 1.1025 | 1.1652 | +10.27% | ✓ |

**Finest (D=32)**: `C_a(E2, D_halfway) = 1.1027` vs ref `1.0` →
`+10.27%` (≤ 15% band, **PASS**).
E1/E2 in-phase agreement: `0.02%` (≤ 1% consistency gate).
Finest auxiliary: `C_D(E2, D_halfway) = 1.3926`,
`U_amp = 0.01971`, `a0/nominal = 0.9855`,
`τ = 0.5048`, `ν = 0.001600`.

### Predeclared analytic bias budget (before the R3 run)

| Term | Bias | Basis |
|---|---|---|
| Same-mask potential geometry offset (D_halfway) | -4.07% | `potential_reference` → C_a = 0.9593 |
| Exact unsteady-Stokes viscous correction (β=400) | +7.98% | Re Γ(β) = 1.0798 |
| Finite-Ma acoustic compressibility K(z)−1 | +2.76% | z = 0.1088 → K = 1.0276 |
| **Predicted total in-phase** | **1.0645** | product of the three |
| **Measured (finest, E2/D_halfway)** | **1.1027** | +10.27% |

## ⑤ Reproduction

```bash
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-ADDED-MASS-CA2/run.py --D 16,24,32 --box 8.0 --kc 1.0 --u0 0.02 --beta 400.0 --out runs/osc_cyl_added_mass_ca2_r3
```

Runtime: 37s (D=16) / 112s (D=24) /
304s (D=32) on the cluster node (4 threads, float64);
full ladder ≈ 7.5 min.  Deterministic:
two independent cluster submissions (cj12402 / cj12407) were bit-equivalent.

## ⑥ Figures

- `fig_convergence.png` — R3 ladder C_a (E2/D_halfway, E1, D_area) + R2 ladder + 15% band + inviscid reference + analytic budget line.
- `fig_force_trace.png` — finest E2 Ladd force F(t) with Morison fit; U(t) with 2-harmonic fit.
- `fig_field.png` — peak-velocity-phase |u| field (D=16, R3 regime).
- `fig_regime.png` — (left) C_a vs acoustic compactness z (LBM vs K(z) theory);
  (right) C_a vs β (LBM vs same-mask potential × Re Γ(β), with 15% band).

## ⑦ Limitations

1. **D_halfway is the predeclared headline**; the area-equivalent D_area reading
   (`1.1652`, `+16.52%`) is **outside** the 15% band
   at D=32 — same measured force, different geometric diameter convention.
2. **Residual +3.8%** vs the analytic budget
   (1.0645): not separately isolated; consistent with the staircase viscous
   layer being under-resolved (Stokes layer δ/D = 0.056 → 1.8 cells at D=32).
3. **KC=1 nonlinearity** is small (KC-scan: −1.3% in-phase at KC=2 vs KC=1), so the
   residual is not attributed to nonlinearity.
4. **β=400 Stokes layer** is under-resolved at D=16 (0.9 cells); the ladder is
   spec-fixed at 16/24/32 (no D=64).
5. **Scope**: conclusions hold for this configuration only (doubly-periodic 8D box,
   KC=1, β=400, D2Q9-BGK, float64, halfway BB, Guo source).  The R2 regime
   (u0=0.04, β=100) remains **FAIL** by the predeclared rule and its record is kept.

## ⑧ Artifacts

- `spec.json` (TensorBench contract), `case.json` (params), `run.py` (one-click),
  `verdict.json` (PASS), `result.json` (schema-compliant), `results.json` (summary),
  `audit.json` (independent review), `build_readme.py` / `build_report.py` / `gen_figs.py`.
- Run artifacts: `runs/osc_cyl_added_mass_ca2_r3/{res16,res24,res32}/{result.json, ca.json, trace.npz}`.
- Report: `docs/m32751/REPORT.md`; regression gate: `tests/test_ca2_added_mass_regime.py`.
