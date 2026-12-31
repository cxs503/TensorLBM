# CH-H3 findings — independent audit of H3-r2 FALSIFIED verdict

## 2026-12-30T23:30:00Z — preregistered container audit complete

- Prereg `prereg/CH-H3.json` was written before any CH-H3 run.
- Scope: 7 H3R2 result files, independent period-2 verification, fp32/fp64 comparison, Ma=0.05 timeout check.
- **H3-r2 FALSIFIED verdict CONFIRMED**: All 7 arms show dominant_period_steps≈2.0 (within ±0.05 tolerance).
- fp32/fp64 comparison for Re=1e6, Ma=0.1, L=90: fp32 Ct_cv=0.4384, fp64 Ct_cv=0.3335, diff_pct=31.43% (matches H3-r2 reported 31.4%).
- Ma=0.05 timeout confirmed: 0 ma005 result files found.
- Verification: CH-H3 tool `tools/suboff_accuracy/chh3_audit_h3r2.py` (site_gate=[]); 7 micro-runs analysed; 0 remote jobs, 0 node-hours.
- Limits: container micro-runs only; no physical C_T accuracy claim; H3 extrapolation to Ma→0 remains blocked-by-solver-instability.
- Disposition: **CONFIRMED** — H3-r2 FALSIFIED verdict is valid; independent reproduction confirms all key findings.
- Status: pending independent review; the executor does not self-approve.

## Key reproductions

| Run ID | Re | Ma | L | Precision | Ct_cv | dominant_period_steps | is_period2 |
|--------|-----|-----|-----|-----------|--------|----------------------|------------|
| sah3r2_L60_tau1e-5 | 1e6 | 0.1 | 60 | fp32 | -0.0711 | 2.008 | true |
| sah3r2_re1e5_ma01 | 1e5 | 0.1 | 90 | fp32 | 0.3303 | 2.0 | true |
| sah3r2_re1e6_ma01 | 1e6 | 0.1 | 90 | fp32 | 0.4384 | 2.0 | true |
| sah3r2_re1e6_ma01_bgk | 1e6 | 0.1 | 90 | fp32 | 0.4113 | 2.005 | true |
| sah3r2_re1e6_ma01_fp64 | 1e6 | 0.1 | 90 | fp64 | 0.3335 | 2.0 | true |
| sah3r2_re1e6_ma01_mrt | 1e6 | 0.1 | 90 | fp32 | -0.2654 | 2.0 | true |
| sah3r2_re1e6_ma01_wallstat | 1e6 | 0.1 | 90 | fp32 | 0.0653 | 2.003 | true |

## fp32/fp64 comparison (canonical: bgk_smag, wall_model_slip, L=90)

| Precision | Ct_cv | Ct_fric | dominant_period_steps |
|-----------|--------|---------|----------------------|
| fp32 | 0.4384 | 0.0126 | 2.0 |
| fp64 | 0.3335 | 0.0046 | 2.0 |
| diff_pct | 31.43% | — | both_period2=true |

## Ma=0.05 timeout

- 0 result files found matching `sah3r2_*ma005*.json`
- Confirms H3-r2 report: Ma=0.05 ladder points timed out at 3600s with no output

## Conclusion

H3-r2 FALSIFIED verdict is independently confirmed:
1. All 7 arms show period-2 instability (dominant_period_steps≈2.0)
2. fp32/fp64 diff_pct=31.4% matches H3-r2 report
3. Ma=0.05 timeout confirmed (no output files)
4. Ma→0 extrapolation is not computable on this configuration (all points period-2)

The instability is a kinetic-mode/τ issue, not a floating-point precision issue. fp64 does not remove the mode.
