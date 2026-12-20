# Benchmark LBM-MCMP-POISEUILLE-COARSE Round 3 Report

## 1. Problem Description
Benchmark: MCMP two-layer stratified Poiseuille flow in a 2D channel driven by a body force.
Geometry: H=16 (effective height), nx=4, interface fraction f=0.5, viscosity ratio M=3.
Physics: Shan-Chen two-component (SC-MCMP) model with interaction strength G_12=-2.5.
Gates:
- interface_position: ref=0.5, tol=5% (relative error).
- flow_rate_drift: ref=0, abs_band=5% of H.
- spurious_current: S/u_max,mix < 0.005.

Previous rounds (R1, R2) failed on spurious_current (S/u_max=1.460 vs bound 0.005) and interface_position (error 5.02% vs tol 5%).

## 2. Method and Implementation
Solver: TensorLBM D2Q9 BGK collision with Shan-Chen two-component multiphase model.
Force schemes tested: `shift` (default, first-order), `guo` (second-order Guo 2002).
Velocity coupling tested: `self` (component-wise), `mixture` (centre-of-mass), `viscous` (viscosity-weighted).
Interaction force forms tested: `standard` (classic SC), `edm` (exact-difference), `pressure_tensor` (Ramshaw-Phathanapirom).
Wall mode: `mirror` (neutral wetting).
Resolution: H=16 (coarse), H=32 (refined diagnostic).
Steps: 5000 (scored), 20000 (stability check).

## 3. Parameter Table
| Parameter | Value |
|-----------|-------|
| H (effective height) | 16 |
| nx | 4 |
| f (interface fraction) | 0.5 |
| M (viscosity ratio) | 3.0 |
| G_x (body force) | 5e-5 |
| G_12 (interaction strength) | -2.5 |
| tau_lower | 1.0 |
| tau_upper | 2.0 |
| steps | 5000 |
| rho_heavy | 0.7 |
| rho_light | 0.3 |
| interface_width | 3.0 |
| wall_mode | mirror |
| u_eq | self |
| force_scheme | shift |
| sc_form | standard |

## 4. Comparison Table (Ref vs Got)
| Quantity | Ref | Got | Error | Gate |
|----------|-----|-----|-------|------|
| interface_position | 0.5 | 0.525083 | 5.02% | FAIL (>5%) |
| flow_rate_drift | 0.0 | 0.025083 | 2.51% of H | PASS (<5%) |
| spurious_current S/u_max | <0.005 | 1.460366 | 292x over | FAIL |
| Q_mix | 0.055467 | 0.071841 | +29.5% | N/A |

## 5. Convergence/Sensitivity Analysis
- **Force Scheme**: `shift` (S/u_max=1.46) is better than `guo` (S/u_max=1.69). `viscous` variants are unstable.
- **Resolution**: H=32 reduces S/u_max to 0.278 (still 55x over bound). Interface error increases to 7.31%.
- **sc_form**: `standard` is stable. `edm` and `pressure_tensor` diverge for |G_12|>=2 with unequal tau.
- **Model Swap**: Free-energy binary model (D4 diagnostic) passes all gates (S/u_max=8.46e-05, interface error 0.063%), confirming the physics is correct but the SC model is the bottleneck.

## 6. Failure Mode and Artifacts
**Failure Mode**: Honest-FAIL. The Shan-Chen model exhibits large spurious currents at the interface due to the discrete approximation of the interaction force. This is a known limitation of the SC model, especially at strong coupling (|G_12|=2.5) and coarse resolution (H=16). The interface bias (5.02%) is also a consequence of the force scheme's discrete curl.

**Artifacts**:
- `benchmarks/LBM-MCMP-POISEUILLE-COARSE/verdict.json` (Round 3, FAIL)
- `benchmarks/LBM-MCMP-POISEUILLE-COARSE/runs/mcmp_poiseuille_coarse.json`
- `benchmarks/LBM-MCMP-POISEUILLE-COARSE/evidence/scored_run_m33663.json` (if generated)

**Required Conditions for PASS**:
- Switch to Free-Energy binary model (thermodynamically consistent, low spurious currents).
- Or use MRT/TRT collision operator with well-balanced force scheme (beyond current scope).
- Or significantly increase resolution (H>=64) and reduce |G_12| (not allowed by spec).
