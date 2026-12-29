# X114 — X10 normalization and stationarity adversarial audit

## 1. Case and frozen criteria

The audit target is the X10 low-Reynolds staircase for the bare hull. Six real micro-runs use L=40/60 and Re=1000, sqrt(1e7), 10000. The frozen coefficient definition is `C_T = fx / (0.5*rho0*u_in^2*S)` with analytic wetted area. The stationarity contract is the existing strict X86 implementation of protocol §4.

## 2. Method

- Run the production fast path for 40 steps after 8 warmup steps, logging every step.
- Recompute C_T from the raw force history and compare it with both X10 coefficient functions and the production piDL coefficient helper.
- Replay the strict stationarity gate with `flow_through_steps = nx/u_in`.
- Apply 25 predeclared single-defect evidence mutations and require rejection of all 25.

## 3. Results

Analytic area ratio recomputed: `0.315764851272794`; X10 constant: `0.315764851302`; relative difference: `9.249e-11`.

Expected X10/correct ratio is `q*L^2`: 2.88 at L=40 and 6.48 at L=60 for u_in=0.06 and rho0=1. Maximum observed relative error: `8.882e-16`. Maximum production/piDL relative difference: `2.893e-16`.

| run | Re | tail samples | X10/correct analytic | X10/correct piDL | warmup FTT | complete FTT blocks | CI95 % | stationary | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| L40_Re1e3 | 1000 | 4 | 2.880000000 | 2.880000000 | 0.002 | 0 | null | not_stationary | 17.6 |
| L40_Re3p162e3 | 3162.28 | 4 | 2.880000000 | 2.880000000 | 0.002 | 0 | null | not_stationary | 20.5 |
| L40_Re1e4 | 10000 | 4 | 2.880000000 | 2.880000000 | 0.002 | 0 | null | not_stationary | 23.8 |
| L60_Re1e3 | 1000 | 4 | 6.480000000 | 6.480000000 | 0.00133333 | 0 | null | not_stationary | 46.9 |
| L60_Re3p162e3 | 3162.28 | 4 | 6.480000000 | 6.480000000 | 0.00133333 | 0 | null | not_stationary | 36.5 |
| L60_Re1e4 | 10000 | 4 | 6.480000000 | 6.480000000 | 0.00133333 | 0 | null | not_stationary | 44.8 |

The X10 report smoke configuration (steps=50, log_every=10) logs 6 samples at steps `[1, 10, 20, 30, 40, 50]`; the production tail rule retains 1 sample. The six audit runs log every step and retain 4 tail samples.

Stationarity: 6/6 not stationary. Mutation campaign: 25/25 rejected.

## 4. Interpretation and limitations

Both X10 coefficient functions omit the dynamic-pressure and lattice-length-squared factors. At the declared lattice speed their values are q*L^2 times the correctly normalized coefficient for the same raw force: 2.88 at L=40 and 6.48 at L=60. The X10 report also calls the production collision MRT and the boundaries periodic, while the reviewed source implements BGK with inlet/copy-outlet in x, free-slip walls in y, and periodic z. The six micro-runs are not stationary and do not support a physical C_T accuracy claim. This audit does not modify X10 and does not replace the main anchor.

## 5. Error judgment

Normalization identity error is below 1e-12. Physical error against experiment is not evaluated because no run is stationary and the runs are micro-smokes. The answer to whether C_T is within 3% of the benchmark is therefore **not evaluated**, not passed.

## 6. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x114_x10_normalization_audit.py --run
PYTHONPATH=. python3 tools/suboff_accuracy/x114_x10_normalization_audit.py --check
PYTHONPATH=. pytest -q tools/suboff_accuracy/x114_test_x10_normalization_audit.py
```

Independent review is pending.
