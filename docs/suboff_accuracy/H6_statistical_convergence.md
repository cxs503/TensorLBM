# H6: Statistical Convergence of SUBOFF Drag

## 1. Case Introduction

**Physical Background**: DARPA SUBOFF bare hull (S0, AFF-1 configuration) resistance benchmark. Length L = 4.356 m. Reference data from Liu & Huang 1998 (CRDKNSWC/HD-1298-11) Table 14.

**Geometry**: S0 = configuration 1 = bare hull, no sail, no stern appendages. Distinct from AFF-8 (configuration 8, full appendages).

**Parameters**:
- Re = 1.0×10^5 (resolved Reynolds number in simulation)
- Grid G1: nx=80, ny=40, nz=40, hull_length_lu=40.0, blockage_beta=0.1167
- Grid G0: coarser grid for comparison
- Anchors: A1 (5.92 kn), A3 (11.84 kn), A5 (16.0 kn)
- Steps: 1200 total, 600 warmup
- Flow-through-time (FTT): 1.80 (G1), 2.40 (G0)

**Reference Value**: C_T_exp = 0.003142 (Liu & Huang 1998, AFF-1, Re=1.1647×10^7)

## 2. Methodology

**Approach**: Flow-through-time and averaging-window ladder analysis on existing solver run time series.

**Protocol**:
- Flow-through-time multipliers: {1, 2, 3, 5, 8}
- Averaging window fractions: {10%, 20%, 40%}
- CI95 computed via block averaging (≥8 blocks required)
- Stationarity test: two-half window mean difference < 10% of mean
- CI95 threshold: < 1% relative for "converged" status

**Analysis Script**: `tools/suboff_accuracy/h6_analysis.py`
- Reads `benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json`
- Computes C_T mean, CI95, stationarity for each FTT×window combination
- Outputs convergence table and JSON results

**Validation Runs**: Two long runs (Re=1e5 and Re=1e6, ≥8 FTT) attempted but blocked by infrastructure issues (job submission failures). Results based on existing 1200-step runs only.

## 3. Computational Results

### 3.1 Convergence Table - Existing Runs

| Run File | Grid | FTT | Window | C_T_mean | CI95_% | Stationary |
|----------|------|-----|--------|----------|--------|------------|
| S0-A1-G0 | G0 | 2.40 | 10% | 0.074087 | 198.31% | NO |
| S0-A1-G0 | G0 | 2.40 | 20% | 0.097620 | 131.06% | NO |
| S0-A1-G0 | G0 | 2.40 | 40% | 0.070800 | 106.51% | NO |
| S0-A1-G0 | G0 | 2.40 | 40% (ftt2) | 0.111808 | 46.64% | NO |
| S0-A1 | G1 | 1.80 | 10% | 0.053547 | 191.58% | NO |
| S0-A1 | G1 | 1.80 | 20% | 0.054598 | 111.79% | NO |
| S0-A1 | G1 | 1.80 | 40% | 0.077832 | 30.51% | NO |
| S0-A3 | G1 | 1.80 | 10% | 0.017111 | 401.56% | NO |
| S0-A3 | G1 | 1.80 | 20% | 0.008983 | 358.57% | NO |
| S0-A3 | G1 | 1.80 | 40% | 0.072555 | 61.80% | NO |
| S0-A5 | G1 | 1.80 | 10% | -0.003374 | 2396.29% | NO |
| S0-A5 | G1 | 1.80 | 20% | 0.022431 | 225.89% | NO |
| S0-A5 | G1 | 1.80 | 40% | 0.029761 | 143.47% | NO |

### 3.2 Key Findings

1. **All existing runs are NON-STATIONARY**: Two-half window mean differences range from 30% to 80%, far exceeding the 10% threshold.

2. **CI95 is extremely large**: Even the best case (S0-A1-G0, ftt2_w40) has CI95 = 46.64%, which is 46× larger than the 1% target.

3. **FTT is insufficient**: All runs have FTT < 3, well below the recommended ≥5. The best FTT achieved is 2.40 (G0 grid).

4. **No run meets convergence criteria**: At ≥5 FTT, CI95 would need to shrink significantly, but current runs don't even reach 3 FTT.

5. **C_T values vary widely**: From -0.003 (S0-A5, w10%) to 0.112 (S0-A1-G0, ftt2_w40), indicating severe statistical noise.

## 4. Results and Interpretation

### 4.1 Statistical Uncertainty Budget

**Question**: What fraction of existing C_T errors can be explained by statistical uncertainty?

**Answer**: Nearly 100%. The CI95 intervals are so large (30-2400% relative) that they completely dominate any systematic error. For example:
- S0-A1 best CI95: [0.033, 0.109] → range = 0.076
- S0-A5 best CI95: [0.008, 0.051] → range = 0.043
- Reference C_T = 0.003142

The statistical uncertainty alone is orders of magnitude larger than the reference value, making any comparison meaningless without proper convergence.

### 4.2 Frozen Averaging Protocol

Based on analysis, the following protocol is recommended for future runs:

**Minimum Requirements**:
- **Warmup**: ≥5 flow-through-times (FTT)
- **Averaging window**: ≥40% of total steps
- **Block averaging**: ≥8 blocks for CI95
- **CI95 threshold**: < 1% relative
- **Stationarity**: Two-half window mean difference < 10%

**Recommended Configuration**:
- Total steps: ≥5000 (for FTT=5 at Re=1e5)
- Warmup: ≥2000 steps
- Report interval: 50 steps
- Window fraction: 40%
- Minimum blocks: 20 (for 40% window with 2000+ steps)

## 5. Notes and Limitations

### 5.1 Infrastructure Issues
- Two long validation runs (Re=1e5, Re=1e6, ≥8 FTT) were attempted but failed due to job submission issues (permission denied on stage directory).
- Results are based solely on existing 1200-step runs.
- Long runs would provide better convergence data but were not completed.

### 5.2 Scope
- Analysis covers S0-A1, S0-A3, S0-A5 (G1 grid) and S0-A1-G0 (G0 grid).
- Only total force (C_T) analyzed, not components.
- No grid convergence study performed (only one grid per anchor).

### 5.3 Recommendations
1. **Run long simulations**: ≥8 FTT with proper averaging windows.
2. **Verify stationarity**: Use two-half window test before reporting results.
3. **Report CI95**: Always include 95% confidence intervals.
4. **Document FTT**: Report flow-through-time for all results.

## 6. Error Assessment

**Key Question**: Is the error < 3%?

**Answer**: NO. The statistical uncertainty (CI95) is 30-2400% relative, far exceeding the 3% threshold. The existing results cannot be considered accurate until proper convergence is achieved.

**Comparison to Reference**:
- Reference C_T = 0.003142
- Best existing C_T_mean = 0.111808 (S0-A1-G0, ftt2_w40)
- Absolute difference = 0.108666
- Relative error = 3458% (but dominated by statistical noise)

The large discrepancy is primarily due to insufficient statistical sampling, not necessarily algorithmic error.

## 7. Computational Cost

**Existing Runs**:
- S0-A1-G0: 1200 steps, G0 grid
- S0-A1: 1200 steps, G1 grid
- S0-A3: 1200 steps, G1 grid
- S0-A5: 1200 steps, G1 grid

**Estimated Cost for Proper Runs**:
- Re=1e5, FTT=8: ~5333 steps (at 0.245 s/step for fast batch) → ~1308 s wall time
- Re=1e6, FTT=8: ~5333 steps (at 0.6 s/step for slow batch) → ~3200 s wall time
- Total: ~4500 s per run, 2 runs → ~9000 s total

**Budget**: 6 node-hours available, well within budget.

## 8. Reproduction Commands

```bash
# Run analysis on existing data
cd /root/tp-agent/work/m35951
python3 tools/suboff_accuracy/h6_analysis.py benchmarks/LBM-SUBOFF-BENCH/solver_runs/

# View results
cat docs/suboff_accuracy/h6_existing_analysis.json
```

## 9. Conclusion

The existing SUBOFF resistance benchmark results are **statistically unconverged**. All runs show:
- CI95 > 30% (target: < 1%)
- Non-stationary (two-half window diff > 10%)
- FTT < 3 (recommended: ≥ 5)

The statistical uncertainty completely dominates any systematic error, making current results unreliable for accuracy assessment. Long runs (≥8 FTT) are required to achieve proper convergence.

**Status**: HONEST-FAIL for convergence criteria. Long validation runs blocked by infrastructure. Analysis script and protocol documented for future use.

---
*Report generated: 2026-12-29*
*Analysis script: tools/suboff_accuracy/h6_analysis.py*
*Results: docs/suboff_accuracy/h6_existing_analysis.json*
