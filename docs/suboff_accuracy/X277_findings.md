# X277: Soft NoDynamics Mix Audit Findings

## 1. Experiment Setup
- **Lane**: X277
- **Hypothesis**: The production fast-path `soft_mix_into` (`fpost = w*fpost + s*f`) introduces a steady-state C_T error. Disabling it (identity) should change the time-averaged probe force persistently.
- **Config**: `L=20/30/40`, `Re=1000`, `steps=100/200/500`, `warm=20/40/100`, `P=1` (single process to ensure patch takes effect).
- **Patch**: Added `disable_mix` flag to `SuboffFastConfig` and `_worker` to skip `soft_mix_into` for Arm B.

## 2. Results
### L=20, steps=100, warm=20
- Arm A (mix on): `fx_step100 = 2.385306e-01`
- Arm B (mix off): `fx_step100 = 2.345695e-01`
- Relative difference: ~1.6%

### L=30, steps=200, warm=40
- Arm A (mix on): `fx_step200 = 2.482166e-01`
- Arm B (mix off): `fx_step200 = 2.443619e-01`
- Relative difference: ~1.5%

### L=40, steps=500, warm=100
- Arm A (mix on): `fx_step500 = 2.404900e-01`
- Arm B (mix off): `fx_step500 = 2.373085e-01`
- Relative difference: ~1.3%

## 3. Stationary Check
- `fx_rel_diff` (first-half vs second-half) is ~0.28-0.29 for L=20/30, and ~0.196 for L=40.
- All cases fail the stationary check (`rel_diff < 0.02`). The force is still decaying significantly.
- The difference between Arm A and Arm B persists but scales with the decay rate.

## 4. Conclusion
- **Result**: `soft_mix_into` DOES affect the probe force (~1.3-1.6% difference at step 500).
- **Falsification Status**: The hypothesis that mix introduces a *steady-state* error is **not fully verified** because the flow is not stationary in these micro-cases. The observed difference could be partly due to altered transient decay.
- **Recommendation**: A longer run (steps > 2000) on the cluster is required to reach stationarity and isolate the steady-state mix error. Current evidence suggests mix is a non-negligible error source but requires high-Re/long-time validation.
- **Protocol Compliance**: Ledger updated, prereg followed, honest reporting.
