# DONE — implementation complete, pending independent verification — Spalding low-speed AD dead zone removed

## 1. Case introduction

The production Spalding exchange wall model solves the implicit relation `speed = u_tau * u+(y2*u_tau/nu)` at sparse boundary nodes.  This audit uses one scalar boundary-node state, not a full hull grid.  The fixed parameters are `y2=2.0` and `nu=1e-4`; the controlled variable is the tangential speed.  Eight positive speeds from `1e-300` through `1e-14` probe the former activation floor and the small-`u+` numerical regime.

| item | value |
|---|---|
| wall distance | `2.0e+00` |
| lattice viscosity | `1.0e-04` |
| low-speed cases | `8` |
| gradient checks | `24` |
| source SHA-256 | `b5be690c70d570c2b06f4d28ead9d18f1c52b9acef3a6b993798721a51b59951` |

## 2. Method

The pre-fix forward path is retained as a negative control.  An independent scalar bisection, written without calling the production root solver, provides the forward reference.  Central finite differences call the production forward path and are compared with AD for `speed`, `y2`, and `nu`.  The Spalding damping polynomial is evaluated by its Taylor series for `kappa*u+ < 1e-3` to avoid cancellation at small `u+`; ordinary values retain the former expression.  The backward pass uses the root identity `u+ = speed/u_tau` instead of a second absolute-floor bisection.

| predeclared gate | threshold |
|---|---:|
| forward relative error | `1e-12` |
| AD/FD relative error | `1e-05` |
| FD relative step | `1e-05` |
| normal-speed forward control | bitwise equal |
| zero-speed control | zero output and zero gradients |
| non-finite input control | reject NaN/Inf for all three inputs |

## 3. Numerical results

| speed | pre-fix root | fixed root | independent root | forward rel. error | max AD/FD rel. error |
|---:|---:|---:|---:|---:|---:|
| 1.0e-18 | 0.000000000000e+00 | 7.071067811865e-12 | 7.071067811865e-12 | 1.371e-15 | 4.452e-11 |
| 1.0e-16 | 0.000000000000e+00 | 7.071067811865e-11 | 7.071067811865e-11 | 1.462e-15 | 2.547e-10 |
| 1.0e-15 | 0.000000000000e+00 | 2.236067977500e-10 | 2.236067977500e-10 | 1.618e-15 | 2.056e-10 |
| 1.0e-14 | 0.000000000000e+00 | 7.071067811865e-10 | 7.071067811865e-10 | 1.755e-15 | 1.182e-10 |
| 1.0e-24 | 0.000000000000e+00 | 7.071067811865e-15 | 7.071067811865e-15 | 6.694e-16 | 1.524e-10 |
| 1.0e-30 | 0.000000000000e+00 | 7.071067811865e-18 | 7.071067811865e-18 | 1.307e-15 | 5.545e-11 |
| 1.0e-100 | 0.000000000000e+00 | 7.071067811865e-53 | 7.071067811865e-53 | 1.311e-15 | 1.207e-11 |
| 1.0e-300 | 0.000000000000e+00 | 7.071067811865e-153 | 7.071067811865e-153 | 1.199e-15 | 1.703e-10 |

- Pre-fix zero-root cases: `8/8`; maximum pre-fix forward relative error `1.000e+00`.
- Fixed maximum forward relative error: `1.755e-15`.
- Fixed maximum AD/FD relative error: `2.547e-10`.
- Normal-speed bitwise control: `True`.
- Zero-velocity control: `True`.
- Non-finite inputs rejected: `6/6`.

## 4. Figure

No field image is committed because this is a scalar AD correctness audit rather than a spatial flow calculation.  The table above is the decision figure: it binds each pre-fix zero, fixed root, independent reference, and worst gradient deviation to the same speed.

## 5. Notes and limitations

The root cause was an activation mask `speed > 1e-14` in both forward and backward passes.  A second absolute floor in the wall-law argument and cancellation in the damping polynomial would have corrupted still smaller positive speeds, so both were addressed.  Negative speeds retain the established clamp-to-zero convention.  Exactly zero speed retains the established zero-gradient convention.  This probe does not evaluate a SUBOFF grid, drag coefficient, experimental uncertainty, or long-rollout stability, and it does not replace professional review or sign-off.

## 6. Error judgement

Against the independent scalar reference, the largest fixed forward relative deviation is `1.755e-15`.  Against central finite differences of the production forward path, the largest AD relative deviation is `2.547e-10`.  Both are below 3% and below the stricter predeclared software thresholds.  No experimental resistance reference is in scope, so the engineering question whether SUBOFF `C_T` error is below 3% is not evaluated here. Independent verification remains pending.

## Reproduction

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 tools/theme_adapp_1230_1356_06_spalding_low_speed.py \
  --output docs/theme_adapp_1230_1356_06/results.json \
  --report docs/theme_adapp_1230_1356_06/report.md
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_adapp_1230_1356_06_spalding_low_speed.py
```
