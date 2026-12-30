# X170 — fixed-Re Mach sensitivity of diagnostic SUBOFF drag

**Adjudication: DETECTED_MICRO.**

## Scope and controlled comparison

The production bare-hull wall-model runner is used at Re=1000 for L=20 and L=30. The lattice speeds 0.03, 0.06 and 0.09 correspond to Mach numbers 0.05196152, 0.10392305, 0.15588457. Reynolds number, geometry, collision model, wall treatment and sampled flow-through time are fixed to the nominal target; integer-step rounding is less than one step and the actual FTT is recorded per arm. Each arm is repeated once and the full pre-warmup history is retained.

C_T normalization: `C_T = F_x / (0.5 * rho0 * u_in^2 * S_analytic), rho0=1; F_x is the production control-volume force and S_analytic is the analytic bare-hull wetted area reported by the runner`.

## Geometry gates

| L | Cb | Cb error % | L/D | L/D error % | D/L | D/L error % | pass |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 20 | 0.791900 | 1.012500 | 8.570000 | 0.000000 | 0.11668000 | 0.050803 | True |
| 30 | 0.791900 | 1.012500 | 8.570000 | 0.000000 | 0.11668000 | 0.050803 | True |

## Production micro runs

| L | u_in | Ma | repeat | steps | warmup FTT | sample FTT | C_T | F_x | half diff % | trend % | CI95 % | status |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 20 | 0.03 | 0.05196152 | False | 94 | 0.010500 | 0.060000 | 0.5404165611 | 0.0307160199 | 8.456842 | 9.257639 | n/a | 未定常 |
| 20 | 0.03 | 0.05196152 | True | 94 | 0.010500 | 0.060000 | 0.5404165611 | 0.0307160199 | 8.456842 | 9.257639 | n/a | 未定常 |
| 20 | 0.06 | 0.10392305 | False | 47 | 0.010500 | 0.060000 | 0.2974843484 | 0.0676332727 | 11.535029 | 12.596712 | n/a | 未定常 |
| 20 | 0.06 | 0.10392305 | True | 47 | 0.010500 | 0.060000 | 0.2974843484 | 0.0676332727 | 11.535029 | 12.596712 | n/a | 未定常 |
| 20 | 0.09 | 0.15588457 | False | 32 | 0.011250 | 0.060750 | 0.2222818888 | 0.1137058681 | 20.025877 | 3.897552 | n/a | 未定常 |
| 20 | 0.09 | 0.15588457 | True | 32 | 0.011250 | 0.060750 | 0.2222818888 | 0.1137058681 | 20.025877 | 3.897552 | n/a | 未定常 |
| 30 | 0.03 | 0.05196152 | False | 140 | 0.010000 | 0.060000 | 0.1089655199 | 0.0139350299 | 21.225712 | 35.673744 | n/a | 未定常 |
| 30 | 0.03 | 0.05196152 | True | 140 | 0.010000 | 0.060000 | 0.1089655199 | 0.0139350299 | 21.225712 | 35.673744 | n/a | 未定常 |
| 30 | 0.06 | 0.10392305 | False | 70 | 0.010000 | 0.060000 | 0.0567790240 | 0.0290446885 | 71.178571 | 15.338105 | n/a | 未定常 |
| 30 | 0.06 | 0.10392305 | True | 70 | 0.010000 | 0.060000 | 0.0567790240 | 0.0290446885 | 71.178571 | 15.338105 | n/a | 未定常 |
| 30 | 0.09 | 0.15588457 | False | 47 | 0.010500 | 0.060000 | 0.0356725926 | 0.0410578300 | 96.634957 | 50.836040 | n/a | 未定常 |
| 30 | 0.09 | 0.15588457 | True | 47 | 0.010500 | 0.060000 | 0.0356725926 | 0.0410578300 | 96.634957 | 50.836040 | n/a | 未定常 |

## Fixed-Re comparisons

| L | slope dC_T/dMa | R² | min C_T | max C_T | max span % | monotonic | classification |
|---:|---:|---:|---:|---:|---:|:---:|:---|
| 20 | -3.061252311 | 0.91520052 | 0.2222818888 | 0.5404165611 | 90.02259029 | decreasing | DETECTED_MICRO |
| 30 | -0.7052615218 | 0.94344942 | 0.0356725926 | 0.1089655199 | 109.16587622 | decreasing | DETECTED_MICRO |

## Decision and limitations

The predeclared rule returns **DETECTED_MICRO**. A span below 1% is NOT_DETECTED_MICRO, a span above 5% is DETECTED_MICRO, and the intermediate band is INCONCLUSIVE_MICRO. The rule is applied separately at each L and then aggregated without changing thresholds.

All runs are shorter than 0.1 flow-through time and are non-stationary. Fixed Re still couples Mach number to collision and wall viscosity through `nu=u*L/Re`; therefore a detected trend is a Ma/viscosity coupling response, not proof of a thermodynamic compressibility error. No main-anchor C_T error or `<3%` accuracy statement is made. Status: **待独立复核**.

## Adversarial audit disposition

Target: `H3 / existing low-Re u_in sensitivity evidence`. Reviewed source commit and raw artifact are recorded in the JSON evidence.

Independence limitations: the runs and review use the same repository and production wall-model runner; no independent solver, independent model or human review has been performed. The control-volume force is solver output, not an external measurement.

| severity | finding | evidence | remediation |
|---|---|---|---|
| BLOCKING | Fixed Re does not isolate Mach number from viscosity | C_T decreases monotonically with u_in at both L; max relative spans are 90.02259029% and 109.16587622%. Because nu=u*L/Re, the same intervention changes collision tau and wall viscosity. | Describe the result as a coupled Ma/viscosity response; use an incompressible or independently viscosity-controlled solver to isolate compressibility. |
| HIGH | Every micro run is non-stationary | All runs are shorter than 0.1 FTT, have zero complete FTT blocks, and fail the warm-up, split/trend and CI95 preconditions. | Keep the values diagnostic only; require the frozen stationarity triple before any accuracy comparison. |
| MEDIUM | Nominal sample windows differ by integer-step rounding | Actual sample FTT ranges from 0.05999999999999999 to 0.06075; the maximum difference is below one solver step. | Retain actual per-arm FTT in evidence and repeat with speeds that make the target window an integer number of steps if finer alignment is needed. |
| LOW | Bitwise repeats establish determinism, not uncertainty | All six repeat pairs have max_abs_ct_delta=0.0, but only three Mach levels are sampled. | Do not report a statistical CI from repeat identity; add independent levels or an independent solver for uncertainty quantification. |

Checks not run: main-anchor stationary confirmation, experimental C_T comparison, independent solver/model review, and long-time or remote-GPU convergence.

Disposition: **REQUEST_CHANGES_TO_CAUSAL_INTERPRETATION** — Approve the micro sensitivity evidence with notes; request changes to any interpretation that attributes the observed u_in trend solely to Mach/compressibility.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x170_fixed_re_ma_sensitivity.py --check
PYTHONPATH=src:. python3 tools/suboff_accuracy/x170_independent_recompute.py
PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x170_test_fixed_re_ma_sensitivity.py
```
