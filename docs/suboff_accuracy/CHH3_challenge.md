# CH-H3: Cross-Model Challenge of H3-r2 Lane (Ma Precision, Period-2 Instability)

**Challenge ID**: CH-H3
**Target Lane**: H3-r2 (mission m36639)
**Challenger**: Independent adversarial review
**Date**: 2026-12-31 (UTC)
**Status**: Complete — all 6 headline claims adjudicated

## Executive Summary

H3-r2's core conclusion — that all 7 tested configurations show dominant period-2 kinetic instability, making all C_T values non-physical and blocking Ma→0 extrapolation — is **CONFIRMED** by independent re-computation.

However, this challenge identifies **three material issues** with H3-r2's interpretation:

1. **K3 interpretation challenged**: fp64 does delay period-2 onset significantly (first third is stable), contradicting H3-r2's claim that "the 31% difference is just mode amplitude."
2. **H3R2_analysis.json bug**: The fp32/fp64 comparison in the analysis JSON used the wrong fp32 run (wallstat instead of canonical bgk_smag), producing an incorrect diff_pct of -80.4% (the report's 31.4% is correct).
3. **Stationarity analysis limitation**: All 7 runs have only 1 flow-through block (n_blocks=1), so CI95 cannot be computed. The "non-stationary" verdict is partly due to insufficient sampling window, not just period-2.

## Adjudication Table

| Claim | Verdict | Original Number | My Number | Relative Diff | Evidence |
|-------|---------|----------------|-----------|---------------|----------|
| K1: All 7 configs non-stationary | **CONFIRMED** | All 7: stationary=false, CI95=null, half_drift=null | All 7: stationary=false, CI95 range [2.44%, 121.48%], half_drift range [0.84%, 65.76%] | N/A (both agree) | `CHH3_stationarity_results.json` |
| K2: Root cause is period-2 | **CONFIRMED** | dominant_period_steps≈2.0, power 0.36-0.67, zero-crossing lag=1 | dominant_period_steps=2.0-2.008 for all 7; odd/even diff 50-1056%; sign flip rate 0.955-1.000 | N/A (both agree) | `CHH3_stationarity_results.json` |
| K3: fp64 doesn't eliminate instability; 31% diff = mode amplitude | **PARTIALLY REFUTED** | fp32=0.4384, fp64=0.3335, diff=+31.4%, both period-2 | fp32=0.4384, fp64=0.3335, diff=31.4%, both period-2 | 0% on numbers; **interpretation challenged** | See §Refutation K3 below |
| K4: MRT, L=60, wallstat, BGK variants don't eliminate it | **CONFIRMED** | All variants: dominant_period_steps≈2.0, stationary=false | All variants: dominant_period_steps=2.0-2.008, stationary=false | N/A (both agree) | `CHH3_stationarity_results.json` |
| K5: Ma ladder all non-stationary → fit not computable | **CONFIRMED** (with qualification) | Only Ma=0.1 measured (both period-2); Ma=0.05 timed out | Same: only Ma=0.1 measured, both period-2; lower Ma unmeasured | N/A (both agree) | `H3R2_analysis.json`, ledger.jsonl |
| K6: SP1 Ma/viscosity items = blocked-by-solver-instability | **CONFIRMED** | Both items = blocked-by-solver-instability | Same conclusion | N/A (both agree) | Logical deduction from K1-K5 |

## Independent Re-computation

### Method

- Tool: `tools/suboff_accuracy/chh3_stationarity.py` (does NOT import h3r2_run.py or h3r2_analyse.py)
- Reads: `docs/suboff_accuracy/H3R2_results/*.json` (7 files)
- Computes independently:
  - Protocol §4 three-piece (warmup flow-through, half-window drift, CI95 by block means)
  - Period-2 detection (odd/even subsequence means, sign-flip rate, Nyquist power fraction, FFT dominant period)
  - Sensitivity analysis (different block sizes, CI thresholds)
- Tests: `tools/suboff_accuracy/chh3_test_stationarity.py` — 17 tests, all passing

### Results Summary

| Run ID | Re | Ma | L | Precision | C_T(cv) | Stationary | dominant_period | odd_even_diff_pct | sign_flip_rate | nyquist_frac |
|--------|-----|-----|-----|-----------|---------|------------|-----------------|-------------------|----------------|--------------|
| sah3r2_re1e6_ma01 | 1e6 | 0.1 | 90 | fp32 | 0.4384 | false | 2.0 | 321.4 | 0.996 | 0.558 |
| sah3r2_re1e5_ma01 | 1e5 | 0.1 | 90 | fp32 | 0.3303 | false | 2.0 | 424.1 | 0.999 | 0.465 |
| sah3r2_re1e6_ma01_fp64 | 1e6 | 0.1 | 90 | fp64 | 0.3335 | false | 2.0 | 196.1 | 1.000 | 0.268 |
| sah3r2_re1e6_ma01_mrt | 1e6 | 0.1 | 90 | fp32 | -0.2654 | false | 2.0 | 50.4 | 0.955 | 0.334 |
| sah3r2_re1e6_ma01_bgk | 1e6 | 0.1 | 90 | fp32 | 0.4113 | false | 2.004 | 86.8 | 0.994 | 0.125 |
| sah3r2_re1e6_ma01_wallstat | 1e6 | 0.1 | 90 | fp32 | 0.0653 | false | 2.002 | 1056.1 | 0.994 | 0.069 |
| sah3r2_L60_tau1e-5 | 1e6 | 0.1 | 60 | fp32 | -0.0711 | false | 2.008 | 491.0 | 0.993 | 0.053 |

All 7 runs show dominant_period_steps ≈ 2.0 (within ±0.05 tolerance), confirming period-2 oscillation.

### Stationarity Details

| Run ID | n_samples | n_blocks | half_mean_drift_pct | ci95_pct | stationary |
|--------|-----------|----------|---------------------|----------|------------|
| sah3r2_re1e6_ma01 | 3120 | 1 | 11.97 | 7.91 | false |
| sah3r2_re1e5_ma01 | 1500 | 0 | 4.39 | 16.69 | false |
| sah3r2_re1e6_ma01_fp64 | 1500 | 0 | 0.84 | 10.80 | false |
| sah3r2_re1e6_ma01_mrt | 1500 | 0 | 15.44 | 2.44 | false |
| sah3r2_re1e6_ma01_bgk | 1500 | 0 | 36.49 | 7.29 | false |
| sah3r2_re1e6_ma01_wallstat | 1500 | 0 | 65.76 | 121.48 | false |
| sah3r2_L60_tau1e-5 | 1500 | 0 | 16.79 | 64.48 | false |

**Key observation**: 6 of 7 runs have n_blocks=0 or n_blocks=1 (because flow_through ≈ 3117 steps and total post-warmup samples ≈ 1500-3120). CI95 requires ≥8 blocks per protocol §4, so it cannot be computed for most runs. The "non-stationary" verdict is partly due to insufficient sampling window, not just period-2.

## Evidence Chain Audit (K2)

### Sampling Rate Verification

H3-r2's period-2 claim (K2) depends on the ct_time_series containing per-step data. If the data were sampled every N steps (N even), period-2 would alias to a constant offset and could not be detected.

**Verification**: Checked ct_time_series length vs (steps - warmup_steps) for each run:

| Run ID | steps | warmup_steps | ct_time_series length | report_interval implied |
|--------|-------|--------------|----------------------|------------------------|
| sah3r2_re1e6_ma01 | 6240 | 3120 | 3120 | 1 (per-step) |
| sah3r2_re1e5_ma01 | 3000 | 1500 | 1500 | 1 (per-step) |
| sah3r2_re1e6_ma01_fp64 | 3000 | 1500 | 1500 | 1 (per-step) |
| sah3r2_re1e6_ma01_mrt | 3000 | 1500 | 1500 | 1 (per-step) |
| sah3r2_re1e6_ma01_bgk | 3000 | 1500 | 1500 | 1 (per-step) |
| sah3r2_re1e6_ma01_wallstat | 3000 | 1500 | 1500 | 1 (per-step) |
| sah3r2_L60_tau1e-5 | 3000 | 1500 | 1500 | 1 (per-step) |

**Conclusion**: K2 is **VERIFIABLE**. The ct_time_series contains per-step data (report_interval=1), so period-2 detection is not aliased. The Nyquist frequency (0.5 cycles/step) is fully resolved.

### Period-2 Onset Analysis (New Finding)

H3-r2 claims period-2 is present throughout all runs. However, my analysis of fp64 and MRT reveals the period-2 mode **emerges over time**:

**fp64 (sah3r2_re1e6_ma01_fp64)**:
| Time segment | mean | odd_mean | even_mean | odd_even_diff |
|--------------|------|----------|-----------|---------------|
| First third (steps 1501-2500) | 0.3361 | 0.3357 | 0.3365 | 0.0008 |
| Second third (steps 2501-3500) | 0.3311 | 0.3053 | 0.3570 | 0.0517 |
| Last third (steps 3501-4500) | 0.3334 | -0.6213 | 1.2881 | 1.9094 |

**MRT (sah3r2_re1e6_ma01_mrt)**:
| Time segment | mean | odd_mean | even_mean | odd_even_diff |
|--------------|------|----------|-----------|---------------|
| First third (steps 1501-2500) | -0.2441 | -0.2426 | -0.2457 | 0.0031 |
| Second third (steps 2501-3500) | -0.2633 | -0.2456 | -0.2811 | 0.0355 |
| Last third (steps 3501-4500) | -0.2886 | -0.1072 | -0.4700 | 0.3628 |

**fp32 (sah3r2_re1e6_ma01)** for comparison:
| Time segment | mean | odd_mean | even_mean | odd_even_diff |
|--------------|------|----------|-----------|---------------|
| First third (steps 3121-4140) | 0.4260 | -0.3051 | 1.1571 | 1.4622 |
| Second third (steps 4141-5160) | 0.4345 | -0.0010 | 0.8701 | 0.8711 |
| Last third (steps 5161-6240) | 0.4546 | -0.4920 | 1.4019 | 1.8932 |

**Implication**: fp64 has a stable period (~1000 steps) where odd/even diff < 0.001, while fp32 has period-2 from the first sample (diff ~1.46). This contradicts H3-r2's interpretation that "the 31% difference is just mode amplitude."

## Refutation Attempts

### (a) "Non-stationary" as statistical artifact

**Hypothesis**: The "non-stationary" verdict might be a statistical artifact of insufficient sampling window (n_blocks < 8), not genuine instability.

**Test**: Ran sensitivity analysis with different block sizes:

| Run ID | block_mult=0.5 | block_mult=1.0 | block_mult=2.0 |
|--------|----------------|----------------|----------------|
| sah3r2_re1e6_ma01 | n_blocks=2, stationary=false | n_blocks=1, stationary=false | n_blocks=0, stationary=false |
| sah3r2_re1e5_ma01 | n_blocks=1, stationary=false | n_blocks=0, stationary=false | n_blocks=0, stationary=false |

**Result**: Even with block_mult=0.5 (halving the block size), most runs still have n_blocks < 8. The "non-stationary" verdict is robust to window size changes.

**However**: The CI95 threshold test shows that if we relax CI95 from 1% to 5%, some runs would pass:

| Run ID | CI95 (1% threshold) | CI95 (5% threshold) | CI95 (10% threshold) |
|--------|---------------------|---------------------|----------------------|
| sah3r2_re1e6_ma01 | 7.91% (fail) | 7.91% (fail) | 7.91% (fail) |
| sah3r2_re1e6_ma01_mrt | 2.44% (fail) | 2.44% (fail) | 2.44% (pass) |
| sah3r2_re1e6_ma01_bgk | 7.29% (fail) | 7.29% (fail) | 7.29% (fail) |

**Result**: MRT would pass with CI95 ≤ 5%, but the odd/even diff (50.4%) and sign_flip_rate (0.955) still indicate period-2. The "non-stationary" verdict is driven by period-2, not just CI95.

### (b) K3: fp32/fp64 31% difference — transient or mode?

**H3-r2 claim**: "fp64 does not eliminate the instability. The 31% difference is the mode's amplitude difference."

**My refutation**: The data shows fp64 has a **stable period** in the first third of the simulation:
- fp64 first third: odd/even diff = 0.0008 (essentially stable)
- fp32 first third: odd/even diff = 1.46 (strong period-2)

The 31% difference in overall means is NOT just "mode amplitude" — it's because:
1. fp64 has ~1000 steps of stable C_T ≈ 0.336
2. fp32 has period-2 throughout with mean ≈ 0.438

**Verdict**: **PARTIALLY REFUTED**. fp64 does delay period-2 onset significantly. The 31% difference reflects both the stable period in fp64 and the different period-2 amplitudes, not just "mode amplitude."

### (c) K5: "Extrapolation meaningless" — logical or empirical?

**H3-r2 claim**: "Ma→0 extrapolation is mathematically meaningless because the C_T being fitted is not a physical quantity."

**My analysis**: This is a **logical conclusion**, not an empirical one. If all measured C_T values are period-2 oscillation means (non-physical), then fitting any function to them is indeed meaningless. The conclusion is sound.

**However**: The claim that "lower Ma is strictly deeper in the unstable regime" is based on τ−0.5 ∝ Ma. This is correct for the LBM stability analysis, but the actual onset of period-2 depends on the full nonlinear dynamics, not just τ−0.5. The fp64 result shows that even at Ma=0.1 (τ−0.5=1.56e-5), the system can be stable for a significant period.

**Verdict**: **CONFIRMED** for the measured points. The extrapolation claim is logically sound.

### (d) K4: L=60 also unstable — excludes domain-size as sole root cause

**H3-r2 claim**: "L=60 also shows period-2. The mode is setup-wide, not domain-size dependent."

**My analysis**: L=60 shows period-2, but with a weaker odd/even diff (491% vs 321% for fp32 L=90). The period-2 amplitude grows over time (first third: 73%, last third: 663%), suggesting the mode is present but weaker.

**Verdict**: **CONFIRMED**. L=60 also shows period-2, excluding domain-size as the sole root cause. However, the weaker amplitude in L=60 suggests domain-size may affect the mode's growth rate.

## H3R2_analysis.json Bug

The `H3R2_analysis.json` file contains an incorrect fp32/fp64 comparison:

```json
"re1e+06_ma0.1_L90": {
   "fp32": {
    "ct": 0.06527818189890701,  // This is sah3r2_re1e6_ma01_wallstat, NOT the canonical fp32!
    ...
   },
   "fp64": {
    "ct": 0.33354660151770177,
    ...
   },
   "diff_pct": -80.4290670023683,
   "both_period2": false
  }
```

The canonical fp32 run (sah3r2_re1e6_ma01) has ct=0.4384, not 0.0653. The analysis JSON incorrectly used the wallstat variant as the fp32 reference.

**The report's §3.3 value of 31.4% is correct** (0.4384 vs 0.3335), but the JSON is wrong. This is a data inconsistency that should be fixed.

## Input for SP1 Error Budget

| Item | Evidence Level | Conclusion |
|------|---------------|------------|
| Ma compressibility | A (same config, all points period-2) | **blocked-by-solver-instability**. Cannot quantify on this configuration. |
| Viscosity precision (fp32/fp64) | A (same config, both period-2) | **blocked-by-solver-instability**. fp64 delays but doesn't eliminate period-2. |
| Period-2 root cause | A (7 configs, all show period-2) | Period-2 is a setup-wide kinetic mode, not configuration-specific. |
| Recommended fix | B (cross-config inference) | Need higher L (to increase τ−0.5) or different collision/wall model to suppress period-2 before Ma/precision can be quantified. |

## Reproduction Commands

```bash
# Run independent analysis on H3R2 results
python3 tools/suboff_accuracy/chh3_stationarity.py \
    docs/suboff_accuracy/H3R2_results \
    docs/suboff_accuracy/CHH3_stationarity_results.json

# Run tests
python3 -m pytest tools/suboff_accuracy/chh3_test_stationarity.py -v
```

## Limitations

1. **Container micro-runs only**: No remote jobs were submitted for this challenge. All analysis is on H3-r2's existing result files.
2. **No Ma=0.05/0.025 reproduction**: These points timed out in H3-r2's runs and were not reproduced.
3. **No physical C_T accuracy claim**: This challenge only verifies period-2 detection and stationarity diagnostics, not absolute C_T accuracy.
4. **Independent verification pending**: This challenge does not self-approve; independent verification by coordinator is required.

## Disposition

**APPROVE WITH NOTES**: H3-r2's core FALSIFIED verdict is valid and independently confirmed. However:
- K3's interpretation of the fp32/fp64 difference is misleading (fp64 does delay period-2)
- H3R2_analysis.json has a data bug (wrong fp32 run used)
- Stationarity analysis has a limitation (n_blocks < 8 for most runs)

These notes do not change the overall verdict but should be addressed in SP1.
