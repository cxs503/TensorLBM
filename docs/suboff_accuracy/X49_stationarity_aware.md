# X49 — stationarity-aware benchmark candidates

## Scope

This update recomputes post-warmup C_T, numerical M1, and the shared protocol
stationarity triple from the frozen case and four raw solver artifacts. G1/G2
are inherited from the published verdict and are not recomputed here.

## Results

| run | role | C_T | reference | error (%) | stationary | warmup FTT | half drift (%) | trend (%) | CI95 (%) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| S0-A1 | primary | 0.0879899299215 | 0.00314206627053 | 2700.384280 | False | 0.450000 | 22.365572 | 15.392834 | null |
| S0-A3 | primary | 0.085631905679 | 0.00299197328793 | 2762.054485 | False | 0.450000 | 25.006904 | 183.183006 | null |
| S0-A5 | primary | 0.0657192001533 | 0.00283927785478 | 2214.644903 | False | 0.450000 | 90.822581 | 261.432631 | null |
| S0-A1-G0 | diagnostic | 0.0930298908501 | 0.00314206627053 | 2860.787038 | False | 0.600000 | 18.535988 | 80.693950 | null |

## Verdict

- Overall with S1: **FAIL**
- Overall without S1: **FAIL**
- Primary stationary: 0/3
- Numerical M1 passes: 0/3
- Maximum C_T relative difference: 0.000e+00
- Maximum stationarity relative difference: 0.000e+00

## Interpretation

All four archived runs are not stationary under the protocol. The candidate
verdict therefore fails closed even though the numerical M1 errors are
reproducible. The four top-level warmup metadata conflicts are exposed and
resolved explicitly through window_start_steps.

## Reproduction

```bash
python tools/suboff_accuracy/x49_bench_update.py
python tools/suboff_accuracy/x49_bench_update.py --check
```
