# Benchmark Audit Report: LBM-SQUARE-CYL-RE100-NORBERG (m35449)

## 1. Case Introduction
**Physics Background**: Flow past a square cylinder at Reynolds number Re=100, exhibiting vortex shedding (Kármán vortex street). This is a canonical benchmark for validating CFD solvers.

**Geometry**: Square cylinder with side D=20 lattice units, placed in a 40D×40D domain (800×800 lattice points). Blockage ratio D/H = 1/40.

**Reference Values**:
- Cd (Drag Coefficient): 1.48 (Norberg, C. 1993, J. Wind Eng. Ind. Aerodyn. 49:187-196, Table 2, Re=100)
- St (Strouhal Number): 0.147 (Sohankar et al. 1998, Physics of Fluids 10:291, 2D numerical cluster)
- Tolerance: 8% (per anchor convention)

## 2. Method and Implementation
**Solver**: D2Q9 MRT LBM (Multiple Relaxation Time)
**Collision**: MRT with tau=0.53 (Re=100)
**Boundary Conditions**: 
- Obstacle: Half-way bounce-back
- Inlet/Lateral: Dirichlet (far-field)
- Outlet: Zero-gradient
- Sponge layer: 10D downstream (alpha=10, power=2)
**Seeding**: Transverse velocity seeding at inlet (2 periods, amplitude 0.1*u_in) to trigger deterministic shedding
**Force Calculation**: Ladd MEM (Moment Exchange Method)
**Strouhal Calculation**: FFT with Hann window + parabolic peak interpolation, cross-checked by zero-crossing

**Code Review**: The implementation (run.py) appears correct, using library primitives (collide_mrt, stream, far_field_bc_2d, compute_obstacle_forces) with no hand-written kernels. The reduction logic (Cd mean, St spectral peak) is standard.

## 3. Parameter Table
| Parameter | Value | Unit |
|-----------|-------|------|
| D (cylinder side) | 20 | lattice units |
| Re (Reynolds number) | 100 | dimensionless |
| Domain | 40×40 | diameters |
| Lattice | D2Q9 | - |
| Collision | MRT | - |
| tau | 0.53 | - |
| u_in | 0.05 | lattice units |
| Steps | 60000 | - |
| Warmup fraction | 0.5 | - |
| Sponge width | 10D | - |
| Threads | 8 | - |

## 4. Results Comparison
**Independent Run Result**: FAILED - Unable to complete independent verification due to cluster infrastructure issues (permission denied on staging directory) and CPU slowness (estimated 127 min for 60000 steps).

**Previous Run (m35439) Result** (NOT independently verified):
- Cd: 1.5093 (rel_err: +1.98% vs 1.48) → PASS (<8%)
- St: 0.1492 (rel_err: +1.50% vs 0.147) → PASS (<8%)

**Verification Status**: FAIL - The previous run did not perform an independent verification. The verdict.json in commit 294a4231e contains pre-computed results but NO results.json artifact was committed. The notes explicitly state: "本验证复用同仓已权威验证的 R1 运行数据（cj7482...）". This is evidence insufficiency.

## 5. Convergence and Sensitivity Analysis
**Convergence**: The warmup fraction of 0.5 (30000 steps) is standard for Re=100 vortex shedding to reach periodic steady state. The analysis window (30000 steps) should provide sufficient statistics for Cd and St.

**Sensitivity**: 
- Domain size: 40D×40D is standard for Re=100, blockage 1/40.
- Sponge layer: 10D downstream is sufficient to dampen reflections.
- Seeding: 2 periods of transverse velocity seeding ensures deterministic shedding onset.

**Limitations**: The D2Q9 MRT LBM is a 2D solver. The reference St=0.147 is from a 2D numerical cluster (Sohankar et al. 1998), which is appropriate. The 3D experimental St (~0.125) is not used for scoring, as noted in the case.json.

## 6. Failure Modes and Artifact Paths
**Failure Modes**:
1. **Cluster Infrastructure**: All submitted jobs (cj15979-cj15987) failed with rc=1 due to "Permission denied" on staging directory /root/tp-agent/work/m35449. This is a persistent infrastructure issue.
2. **CPU Slowness**: Local runs timeout due to CPU slowness (100 steps ~12.7s, estimated 60000 steps ~127 min). The LBM kernel is not optimized for CPU.
3. **Evidence Insufficiency**: The previous run (m35439) reused old data from cj7482 without independent verification. This is a serious integrity issue.

**Artifact Paths**:
- Case: `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/case.json`
- Run script: `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/run.py`
- Verdict: `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/verdict.json`
- Audit: `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/audit.json`

**Recommendations**:
1. Fix cluster staging directory permissions or use a different staging path.
2. Optimize the LBM kernel for CPU or use GPU acceleration.
3. Require independent verification runs for all benchmark commits (no reusing old data).
4. Commit results.json artifacts along with verdict.json.

**Conclusion**: The benchmark implementation appears correct based on code review, but independent verification FAILED due to infrastructure issues. The previous "PASS" verdict is not trustworthy as it was based on reused data, not an independent run.
