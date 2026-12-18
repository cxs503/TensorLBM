# Benchmark Report: LBM-MCMP-POISEUILLE-M2-MIX (Round 1)

## 1. Case Introduction
**Benchmark:** MCMP stratified Poiseuille (M=2, mixture viscosity rule, dual grid)
**Physics:** Two-component Shan-Chen MCMP stratified channel; lower/upper component relaxation times tau=1.0/1.5, densities 0.7/0.3; constant body force drives the flow; compare mixture velocity, interface position and total flow to the closed-form two-layer Poiseuille solution.
**Parameters:**
- `f`: 0.5
- `nx`: 4
- `ny`: [25, 33]
- `G_x`: 5e-5
- `G_12`: -2.5
- `tau_lower`: 1.0, `tau_upper`: 1.5
- `rho_heavy`: 0.7, `rho_light`: 0.3
- `nu_lower`: 0.21666666666666665, `nu_upper`: 0.2833333333333333
- `wall_mode`: mirror
- `interface_width`: 3.0
- `wall_convention`: cell-centre: H=ny-1, h=ny//2
- `reference_viscosity_rule`: mixture

## 2. Methodology
- **Solver:** TensorLBM `collide_sc_two_component` (D2Q9).
- **Analytical Reference:** Exact two-layer Poiseuille solution with density-weighted mixture viscosities.
- **Validation:** Compare `Q_total`, `u_interface`, `interface_position`, and `spurious_current_ratio` against reference values.

## 3. Results
**Round 1 (m33168) Verdict:** FAIL
- **Q_total(ny=25):** Ref=0.23144, Got=0.20370 (Error ~12%)
- **Q_total(ny=33):** Ref=0.54860, Got=0.49876 (Error ~9%)
- **u_interface(ny=25):** Ref=0.01440, Got=0.01328 (Error ~7.8%)
- **u_interface(ny=33):** Ref=0.02560, Got=0.02411 (Error ~5.8%)
- **interface_position:** PASS (0.5)
- **spurious_current_ratio:** PASS (<0.005)

**Round 2 (m33198) Verdict:** HONEST-FAIL
- Agent entered a debugging loop reading `src/tensorlbm/multiphase.py` without identifying the root cause.
- No code changes were made.
- No new results computed.

## 4. Error Analysis
The significant error in `Q_total` and `u_interface` suggests a systematic issue in the force application or viscosity calculation.
- **Potential Issue 1:** Mismatch between specified `tau` values and `nu` values in the spec.
  - `nu = (tau - 0.5)/3`. For `tau=1.0`, `nu=0.1666...`, but spec says `nu_lower=0.21666...`.
  - This implies either the `tau` values in the spec are incorrect, or the viscosity calculation in the solver does not follow the standard BGK relation.
- **Potential Issue 2:** Force application in `collide_sc_two_component` might not be correctly scaled for the mixture density or component densities.
- **Potential Issue 3:** Boundary condition implementation (mirror walls) might be causing slip or incorrect no-slip behavior.

## 5. Next Steps
- Review `collide_sc_two_component` in `src/tensorlbm/multiphase.py`.
- Check force application and viscosity calculation consistency with spec.
- Verify `tau` vs `nu` relationship.
- Re-run benchmark with corrected solver.

## 6. Artifacts
- `benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/verdict.json`
- `docs/m33198/report.md`
