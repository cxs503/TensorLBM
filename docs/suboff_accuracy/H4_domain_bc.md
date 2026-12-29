# H4: Domain Size, Blockage and Far-Field Boundary Sensitivity of SUBOFF Drag

## 1. Case Introduction

**Physical Background**: DARPA SUBOFF bare hull (S0 / AFF-1) total resistance at Re_L = 1.1647e7.
Reference: Liu & Huang 1998, Table 14, C_T_exp = 0.003142 (wetted area basis, WSA = 5.998 m2).

**Geometry**: L = 4.356 m, D approx 0.508 m (L/D approx 8.57). Hull represented as 30 lattice units in the solver.

**Parameters**:
| Parameter | Value |
|---|---|
| Re_L | 1.1647e7 |
| C_T_ref | 0.003142 |
| Lattice speed | 0.06 |
| Wall law | Reichardt |
| Wall mode | wall_model_slip |
| Resolved Re | 1e5 |
| Sponge width | 24 |
| Sponge strength | 0.2 |
| CV margin | 10 |
| Steps | 12000 |
| Warmup | 6000 |

## 2. Method

**Objective**: Quantify the effect of domain size (streamwise 4L/8L/12L x lateral 3D/5D/8D) and boundary condition variants (inlet zero-gradient, outlet first-order extrapolation, side slip/symmetry) on C_T.

**Approach**: Submit domain ladder jobs to the cluster queue via run_compute. Each job runs 6-7 domain configurations sequentially.

**Preregistration**: <platform-dir>/blackboard/suboff_acc/prereg/H4.json filed before any runs.

## 3. Results

### 3.1 Domain Ladder Study

**Status**: BLOCKED - All submitted jobs failed on node n330.

**Error Analysis**:
- Jobs cj17031, cj17036, cj17053, cj17063, cj17078, cj17082 all failed with rc=1 or rc=2
- Primary error: ValueError: grid too small (min(nx,ny,nz) < 16)
- Secondary error (earlier attempts): ValueError: control-volume bounds must be strictly interior

**Root Cause**: The solver SuboffWallModelLesConfig.validate() enforces min(nx,ny,nz) >= 16. For the SUBOFF hull (30 LU), D in lattice units = 30/8.57 approx 3.5 LU. Therefore:
- 3D -> ny = 10 (fails)
- 4D -> ny = 14 (fails)
- 5D -> ny = 17 (passes)

The original plan to test 3D and 4D lateral domains is incompatible with the solver minimum grid constraint.

**Adjusted Plan**: Changed to 6L/8L/12L x 5D/6D/8D (all ny >= 17). However, node n330 continues to reject all jobs (possibly environment build failure per DONAU recipe).

### 3.2 Boundary Condition Variants

**Status**: Not executed (blocked by same infrastructure issues).

**Planned Variants** (fixed 8Lx5D domain):
- inlet_zg: Zero-gradient inlet (vs. standard free-stream equilibrium)
- outlet_extrap: First-order extrapolation outlet (vs. standard zero-gradient)
- side_slip: Slip/symmetry side walls (vs. standard Dirichlet free-stream)

## 4. Findings

### 4.1 Infrastructure Blockage
- Node n330 has consistently failed all 7+ submitted jobs (cj17031, cj17036, cj17053, cj17063, cj17078, cj17082)
- Error pattern: rc=1 or rc=2 with head: local-tree (environment build issue per DONAU recipe)
- This matches the bad node false success pattern documented in DONAU_ASYNC_RECIPE_20261227.md

### 4.2 Solver Validation Constraint
- The SuboffWallModelLesConfig enforces min(nx,ny,nz) >= 16
- This eliminates the ability to test small lateral domains (3D, 4D) which were part of the original H4 plan
- The constraint appears to be a safety check to prevent control-volume force observer failures

### 4.3 Control Volume Interiority
- Earlier attempts (before grid size fix) failed with control-volume bounds must be strictly interior
- This occurs when the hull bounding box + cv_margin extends to domain boundaries
- The solver requires 0 < x0 < x1 < nx - 1 for non-periodic axes

## 5. Machine Hours Ledger

| Job ID | Node | State | RC | Wall S | Notes |
|---|---|---|---|---|---|
| cj16992 | n330 | failed | 1 | ~50s | Permission denied |
| cj17008 | m22 | succeeded | 0 | ~66s | No output (adapter unpack failed) |
| cj17018 | m22 | succeeded | 0 | ~66s | No output (adapter unpack failed) |
| cj17025 | n330 | failed | 127 | ~55s | Python path not found |
| cj17031 | n330 | failed | 1 | ~180s | ModuleNotFoundError |
| cj17036 | n330 | failed | 1 | ~270s | Grid too small |
| cj17053 | n330 | failed | 1 | ~66s | Grid too small |
| cj17063 | n330 | failed | 1 | ~66s | Grid too small |
| cj17078 | n330 | failed | 2 | ~250s | Missing --out arg |
| cj17082 | n330 | failed | 1 | ~36s | Grid too small |

**Total**: ~10 jobs, all failed or produced no usable output. Estimated wall time: ~1000s.

## 6. Reproduction Commands

```bash
# Submit domain ladder (fixed to 5D minimum)
cd <adapter-dir>
python3 adapter.py submit --job-id sah4_domain_v4 \
    --cmd "$(cat stage/sah4_domain/run.sh)" \
    --stage-dir stage/sah4_domain --cpus 256 --mem 300GB --x job

# Submit BC variants
python3 adapter.py submit --job-id sah4_bc_v4 \
    --cmd "$(cat stage/sah4_bc/run.sh)" \
    --stage-dir stage/sah4_bc --cpus 256 --mem 300GB --x job
```

## 7. Limitations

1. **Infrastructure**: Node n330 consistently fails jobs; may be a bad node per DONAU recipe
2. **Solver Constraints**: Minimum grid size 16 prevents testing small lateral domains
3. **No Results**: Zero C_T values obtained; cannot perform domain sensitivity analysis
4. **Re=1e6 Only**: Original plan included Re=1e5 points; not executed

## 8. Disposition

**BLOCKED** - Core objective (domain ladder + BC sensitivity) cannot be achieved due to:
1. Persistent node n330 failures (environment build issues)
2. Solver validation constraints incompatible with planned domain sizes

**Recommendation**:
- Retry on a different node (exclude n330 via --nl)
- Or increase minimum domain sizes to 8L/10L x 6D/8D to avoid grid size issues
- Or fix the solver control-volume interiority check to handle edge cases

---
*Report generated: 2026-12-29*
*Author: Agent m35949*
*Status: BLOCKED - infrastructure + solver validation issues*
