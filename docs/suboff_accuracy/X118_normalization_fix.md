# X118 — X10 dynamic-pressure normalization repair proposal

## 1. Case and frozen criterion

The reviewed X10 staircase converts raw lattice force to a coefficient with area-only denominators. The frozen definition is `C_T = fx / (0.5*rho0*u_in^2*S_lu2)`. The repair is isolated in a new module; X10 and its tests are unchanged.

## 2. Method

- Recompute 24 legal parameter combinations through old X10, repaired X118, independent algebra, and the production piDL helper.
- Probe 18 predeclared invalid inputs and require fail-closed behavior.
- Run two real local production-path micro-cases at L=40/60, Re=1000, 30 steps after 5 warmup steps, logging every step.
- Replay the frozen strict stationarity gate on each repaired C_T series.

## 3. Results

- Legal API matrix: **24/24 passed**; maximum relative error **2.907e-16**.
- Invalid inputs: **18/18 rejected**.
- Old X10 / correct ratio: **2.88 at L=40** and **6.48 at L=60** for u_in=0.06 and rho0=1.
- The ratio matches `q*L^2`; it is not a universal constant.

| run | tail samples | old/correct analytic | old/correct piDL | repair/production rel. error | warmup FTT | complete FTT blocks | CI95 % | stationary |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| L40_Re1e3 | 3 | 2.88 | 2.88 | 0.000e+00 | 0.00125 | 0 | null | not_stationary |
| L60_Re1e3 | 3 | 6.48 | 6.48 | 2.137e-16 | 0.000833333 | 0 | null | not_stationary |

Stationarity: **2/2 not stationary**; valid-C_T claims asserted: **0**.

## 4. Error judgment

The normalization identity and repaired/reference comparisons satisfy the predeclared `1e-12` relative gate. No micro-run is stationary, so physical error against the experimental anchor is **not evaluated**. The answer to whether C_T is within 3% is therefore **not evaluated**, not passed.

## 5. Limitations and remediation

- This is a repair proposal and evidence bundle, not a modification of X10.
- The two micro-runs are transient diagnostics; they cannot validate resistance accuracy.
- Integration should replace both X10 denominators, record the area basis, and attach a machine-readable stationarity result before exposing a valid C_T.
- Only total force is used; no pressure/friction decomposition is claimed.
- Independent review is pending; the executor does not self-approve.

## 6. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x118_x10_normalization_fix.py --run
PYTHONPATH=. python3 tools/suboff_accuracy/x118_x10_normalization_fix.py --check
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x118_test_x10_normalization_fix.py
```
