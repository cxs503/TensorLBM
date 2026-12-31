# X59 Archive Audit — Unified Stationarity Review

- **Total archives audited**: 12
- **Stationary**: 0
- **Not stationary**: 12

## Verdict

**FAIL**

## Details

| Source | Run ID | Stationary | Reasons | Warmup FTT | CI95 % |
|---|---|---|---|---|---|
| bench/results.json | S0-A1 | No |  | 0.44999999999999996 | None |
| bench/results.json | S0-A3 | No |  | 0.44999999999999996 | None |
| bench/results.json | S0-A5 | No |  | 0.44999999999999996 | None |
| bench/results.json | S0-A1-G0 | No |  | 0.6 | None |
| X48_fast_force_ct | L12_uniform | No | micro_smoke_not_stationary | None | None |
| X48_fast_force_ct | L12_rest | No | micro_smoke_not_stationary | None | None |
| X48_fast_force_ct | L20_uniform | No | micro_smoke_not_stationary | None | None |
| X48_fast_force_ct | L20_rest | No | micro_smoke_not_stationary | None | None |
| X49_stationarity_aware | S0-A1 | No |  | 0.44999999999999996 | None |
| X49_stationarity_aware | S0-A3 | No |  | 0.44999999999999996 | None |
| X49_stationarity_aware | S0-A5 | No |  | 0.44999999999999996 | None |
| X49_stationarity_aware | S0-A1-G0 | No |  | 0.6 | None |

Note: All archived force histories fail stationarity due to insufficient warmup or transient sampling. No archives are salvageable without re-running with warmup >= 2 FTT.
