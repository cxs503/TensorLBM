# X124 — archived SUBOFF stationarity and extension audit

## Result

- Unique archived run units: **28** (8 dense, 14 sparse, 6 summary-only).
- Structural preconditions failed: **28/28**; eligible archived C_T values: **0/28**.
- X49 reproduction: maximum relative difference **0.000e+00** over four dense benchmark runs.
- X116 status corrections: **4/4** WITHHELD rows become 未定常.
- Domain-length FTT corrections: **14/14** AMR rows (3.5x) and **3/3** sail rows (FTT 6x low).

## Method

Flow-through time is recomputed as streamwise computational-domain length divided by lattice speed. Dense histories are passed to the unchanged X59 gate. Sparse histories are not interpolated or silently treated as dense. The extension planner solves the three structural constraints exactly: warmup ≥2 FTT, post-warmup window ≥20%, and ≥8 complete FTT blocks. It reports a lower bound on additional solver steps and explicitly does not predict future drift, trend, or confidence intervals.

## Unified inventory

| run unit | family | steps | FTT steps | total flow passes | warmup FTT | status | min additional steps | evidence |
|---|---:|---:|---:|---:|---:|---|---:|---|
| S0-A1-G0 | BENCHMARK_DENSE | 1200 | 1000 | 1.2 | 0.6 | 未定常 | 8800 | DENSE_INVALID_PHYSICAL |
| S0-A1 | BENCHMARK_DENSE | 1200 | 1333.33 | 0.9 | 0.45 | 未定常 | 12134 | DENSE_INVALID_PHYSICAL |
| S0-A3 | BENCHMARK_DENSE | 1200 | 1333.33 | 0.9 | 0.45 | 未定常 | 12134 | DENSE_INVALID_PHYSICAL |
| S0-A5 | BENCHMARK_DENSE | 1200 | 1333.33 | 0.9 | 0.45 | 未定常 | 12134 | DENSE_INVALID_PHYSICAL |
| x48:L12_uniform | X48_MICRO_DENSE | 40 | 1200 | 0.0333333 | 0 | 未定常 | 11960 | DENSE_DIAGNOSTIC_NON_ANCHOR |
| x48:L12_rest | X48_MICRO_DENSE | 40 | 1200 | 0.0333333 | 0 | 未定常 | 11960 | DENSE_DIAGNOSTIC_NON_ANCHOR |
| x48:L20_uniform | X48_MICRO_DENSE | 40 | 2000 | 0.02 | 0 | 未定常 | 19960 | DENSE_DIAGNOSTIC_NON_ANCHOR |
| x48:L20_rest | X48_MICRO_DENSE | 40 | 2000 | 0.02 | 0 | 未定常 | 19960 | DENSE_DIAGNOSTIC_NON_ANCHOR |
| amr_arm:matched_re120_u0.050 | AMR_ARM | 300 | 1920 | 0.15625 | 0 | WITHHELD_NON_DENSE | 18900 | SPARSE_CT_HISTORY |
| amr_arm:matched_re120_u0.060 | AMR_ARM | 300 | 1600 | 0.1875 | 0 | WITHHELD_NON_DENSE | 15700 | SPARSE_CT_HISTORY |
| amr_arm:matched_re120_u0.070 | AMR_ARM | 300 | 1371.43 | 0.21875 | 0 | WITHHELD_NON_DENSE | 13415 | SPARSE_CT_HISTORY |
| amr_arm:matched_u_0.050 | AMR_ARM | 300 | 1920 | 0.15625 | 0 | WITHHELD_NON_DENSE | 18900 | SPARSE_CT_HISTORY |
| amr_arm:matched_u_0.065 | AMR_ARM | 300 | 1476.92 | 0.203125 | 0 | WITHHELD_NON_DENSE | 14470 | SPARSE_CT_HISTORY |
| amr_arm:matched_u_0.080 | AMR_ARM | 300 | 1200 | 0.25 | 0 | WITHHELD_NON_DENSE | 11700 | SPARSE_CT_HISTORY |
| amr_arm:replay_tau_0.50036 | AMR_ARM | 300 | 1920 | 0.15625 | 0 | WITHHELD_NON_DENSE | 18900 | SPARSE_CT_HISTORY |
| amr_arm:replay_tau_1.00000 | AMR_ARM | 300 | 1920 | 0.15625 | 0 | WITHHELD_NON_DENSE | 18900 | SPARSE_CT_HISTORY |
| amr_arm:replay_tau_1.50000 | AMR_ARM | 300 | 1920 | 0.15625 | 0 | WITHHELD_NON_DENSE | 18900 | SPARSE_CT_HISTORY |
| amr_arm:replay_tau_4.00000 | AMR_ARM | 300 | 1920 | 0.15625 | 0 | WITHHELD_NON_DENSE | 18900 | SPARSE_CT_HISTORY |
| amr_resladder:L128 | AMR_RESLADDER | 1200 | 2560 | 0.46875 | 0 | WITHHELD_NON_DENSE | 24400 | SPARSE_CT_HISTORY |
| amr_resladder:L160 | AMR_RESLADDER | 1200 | 3200 | 0.375 | 0 | WITHHELD_NON_DENSE | 30800 | SPARSE_CT_HISTORY |
| amr_resladder:L64 | AMR_RESLADDER | 200 | 1280 | 0.15625 | 0 | WITHHELD_NON_DENSE | 12600 | SPARSE_CT_HISTORY |
| amr_resladder:L96 | AMR_RESLADDER | 800 | 1920 | 0.416667 | 0 | WITHHELD_NON_DENSE | 18400 | SPARSE_CT_HISTORY |
| re1000:L80:mix50 | RE1000_BARE | 12000 | 26136 | 0.459137 | 0.0765228 | 未定常 | 249360 | SUMMARY_ONLY |
| sail_e2:L112:mix50 | SAIL_E2_ARCHIVE | 16800 | 13440 | 1.25 | 0.505952 | 未定常 | 117600 | SUMMARY_ONLY |
| sail_e2:L128:mix50 | SAIL_E2_ARCHIVE | 19200 | 15360 | 1.25 | 0.598958 | 未定常 | 134400 | SUMMARY_ONLY |
| sail_e2:L96:mix50 | SAIL_E2_ARCHIVE | 14400 | 11520 | 1.25 | 0.381944 | 未定常 | 100800 | SUMMARY_ONLY |
| tau_ladder_L16:C | TAU_LADDER_L16 | 200 | 320 | 0.625 | 0 | 未定常 | 3000 | SUMMARY_ONLY |
| tau_ladder_L16:E | TAU_LADDER_L16 | 200 | 320 | 0.625 | 0 | 未定常 | 3000 | SUMMARY_ONLY |

## Material findings

### X124-F1 — X116 sail warmup FTT is six times too large

Severity: **high**.

```json
{
  "affected_runs": [
    "sail_e2:L112:mix50",
    "sail_e2:L128:mix50",
    "sail_e2:L96:mix50"
  ],
  "corrected_status": "未定常",
  "reported_flow_through_over_correct_ratio": 0.16666666666666666,
  "warmup_ftt_over_correct_ratio": 6.0
}
```

### X124-F2 — X116 AMR flow_passes uses 6*hull_length instead of the streamwise grid length

Severity: **high**.

```json
{
  "affected_runs": [
    "amr_arm:matched_re120_u0.050",
    "amr_arm:matched_re120_u0.060",
    "amr_arm:matched_re120_u0.070",
    "amr_arm:matched_u_0.050",
    "amr_arm:matched_u_0.065",
    "amr_arm:matched_u_0.080",
    "amr_arm:replay_tau_0.50036",
    "amr_arm:replay_tau_1.00000",
    "amr_arm:replay_tau_1.50000",
    "amr_arm:replay_tau_4.00000",
    "amr_resladder:L128",
    "amr_resladder:L160",
    "amr_resladder:L64",
    "amr_resladder:L96"
  ],
  "all_sparse_histories_withheld": true,
  "reported_over_correct_ratio": 3.5
}
```

### X124-F3 — Re1000 is structurally nonstationary despite the archived convergence claim

Severity: **high**.

```json
{
  "corrected_status": "未定常",
  "flow_through_steps": 26136.0,
  "run_unit_id": "re1000:L80:mix50",
  "total_flow_passes": 0.4591368227731864
}
```

### X124-F4 — All four benchmark dense histories contain non-positive C_T samples

Severity: **blocking_for_archived_C_T**.

```json
{
  "affected_runs": [
    "S0-A1-G0",
    "S0-A1",
    "S0-A3",
    "S0-A5"
  ],
  "nonpositive_counts": {
    "S0-A1": 260,
    "S0-A1-G0": 300,
    "S0-A3": 231,
    "S0-A5": 134
  }
}
```

## Interpretation and limits

No archived run is eligible as a stationary C_T result. The step counts are structural minima, not a promise that extension will pass the statistical gate. Four benchmark histories also contain non-positive C_T samples and require physical/normalization review or rerun rather than simple extension. Sparse AMR histories require dense force logging before X59 can be applied. Summary-only records cannot be rehabilitated without recovering or rerunning the underlying force history.

No solver step, remote job, grid-convergence study, or experimental accuracy claim is made.

## Checks not run

- flow-solver execution
- remote compute
- AFF-1 experimental accuracy comparison
- future stationarity after extension
- independent human review
