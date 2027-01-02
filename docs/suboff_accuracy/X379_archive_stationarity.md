# X379: Q5 Archive Force History Stationarity Audit

## Summary
Total archives audited: 4
Stationary: 0
Non-stationary: 4

## Detailed Results

| Run ID | Anchor | Grid | Re | Stationary | Reason | Warmup Met | Sampling Met |
|--------|--------|------|----|------------|--------|------------|--------------|
| S0-A1-G0 | A1 | G0 | 1.16e+07 | FAIL | rel_diff=0.3200, trend_met=False, ci_met=False | No | Yes |
| S0-A1 | A1 | G1 | 1.16e+07 | FAIL | rel_diff=0.3090, trend_met=False, ci_met=False | No | Yes |
| S0-A3 | A3 | G1 | 2.33e+07 | FAIL | rel_diff=0.3271, trend_met=False, ci_met=False | No | Yes |
| S0-A5 | A5 | G1 | 3.15e+07 | FAIL | rel_diff=0.4835, trend_met=False, ci_met=False | No | Yes |

## Recommendations

- **S0-A1-G0**: Needs ~1000 more steps (Warmup deficit: 1000).
- **S0-A1**: Needs ~1333 more steps (Warmup deficit: 1333).
- **S0-A3**: Needs ~1333 more steps (Warmup deficit: 1333).
- **S0-A5**: Needs ~1333 more steps (Warmup deficit: 1333).

## Method
- X59 fail-closed gate: Warmup >= 2 T_ft, Sampling >= 20% steps, Mean diff <= 2%, CI <= 1%.
- Script: `tools/suboff_accuracy/x379_archive_stationarity.py`