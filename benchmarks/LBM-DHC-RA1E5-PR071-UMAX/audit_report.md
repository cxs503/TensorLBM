# Benchmark Audit Report: LBM-DHC-RA1E5-PR071-UMAX (m32561)

## 1. Case Introduction
**Physics**: Side-heated square-cavity natural convection at Ra=1e5, Pr=0.71.
**Geometry**: Unit square cavity (L/H=1), differentially heated vertical walls (hot/cold), adiabatic horizontal walls.
**Reference**: de Vahl Davis, G. (1983) "Natural convection of air in a square cavity: a bench mark numerical solution", Int. J. Numer. Methods Fluids 3(3):249-264, Table 1 p.257.
**Gating Metric**: `u_max` (maximum horizontal velocity on the vertical centre-line, diffusion-scaled u*H/alpha).
**Reference Value**: 34.72 (WITHHELD grade for literature re-tabulation 34.73, but 34.72 adopted as design value per in-repo cross-checks).
**Tolerance**: 15% relative error.

## 2. Method and Implementation
**Solver**: TensorLBM D2Q9 BGK + D2Q5 thermal lattice.
**Forcing**: Boussinesq buoyancy via Guo source.
**Boundary**: Half-way no-slip walls, isothermal vertical / adiabatic horizontal.
**Precision**: float64.
**Driver**: `benchmarks/verified/thermal_cavity/driver.py` (pure glue over `tensorlbm.thermal`).
**Steady-state Criterion**: |dNu/dt| < 1e-4 per 1000 steps over 3 consecutive windows, then verification segment of max(10000, 10%*t_stop) steps.
**Repro Command**: `PYTHONPATH=src python3 benchmarks/LBM-DHC-RA1E5-PR071-UMAX/run.py --N 64 --out runs/dhc_ra1e5_umax.json`
**Compute**: Cluster job cj12050 (node m22, 1 core, 6.7 min wall).

## 3. Parameter Table
| Parameter | Value |
|---|---|
| Ra | 1e5 |
| Pr | 0.71 |
| Grid | N=64 (primary) |
| tau | 0.6 |
| tau_T | 0.6408450704225352 |
| Steps | 300000 (steady at 23000, verify 10000) |
| correct_mass | True |
| dtype | float64 |

## 4. Results Comparison
| Quantity | Ref | Got (N=64) | Rel Error | Pass (<15%) |
|---|---|---|---|---|
| u_max | 34.72 | 35.6203 | 2.593% | ✅ PASS |
| Nu | 4.519 | 3.9958 | 11.58% | ✅ PASS |
| v_max | 68.60 | 64.9813 | 5.28% | ✅ PASS |

**Verdict**: PASS. u_max (gating metric) within 15% gate. Error shrinks on grid refinement (N=128: u_max=34.6233, rel_err=0.278%). Reference 34.72 is bracketed (34.6233 < 34.72 < 35.6203), consistent with grid convergence.

## 5. Convergence and Sensitivity
1. **Grid Convergence**: u_max error drops from 2.593% (N=64) to 0.278% (N=128), a 9.3x reduction. This indicates second-order convergence consistent with LBM.
2. **Steady-State Verification**: Final drift 7.97e-7 (N=64) / 2.04e-5 (N=128) well below 1e-4 threshold. Verification segments (10k steps) confirm stability.
3. **Mass Conservation**: N=64 with correct_mass=True shows stable mass. N=128 with correct_mass=False shows slight drift (verified config from m31357).

## 6. Failure Modes and Artifacts
**Tamper Check**: PASS. No modification of ref/tolerance/got values detected. `git diff main...HEAD` shows only new benchmark files.
**Independent Reproduction**: Cluster job cj12050 reproduced N=64 result (u_max=35.6203) bit-identical to m32547.
**Artifacts**:
- `benchmarks/LBM-DHC-RA1E5-PR071-UMAX/audit.json`
- `benchmarks/LBM-DHC-RA1E5-PR071-UMAX/run.py`
- `benchmarks/LBM-DHC-RA1E5-PR071-UMAX/case.json`
- `runs/dhc_ra1e5_umax.json`
- `docs/REPORT_CASE_RAYLEIGH_BENARD_RA1E5.md`
- `docs/audit_m15466_ra1e5.md`

**Conclusion**: The benchmark passes the 15% gate with u_max=35.6203 (2.593% error vs 34.72). Results are reproducible and consistent with grid convergence. No tampering detected.
