DONE — implementation complete, pending independent verification — low-speed wall-field AD error 4.240e-16, 8/8 legacy false accepts reproduced

# Low-speed wall-law field AD regression

## 1. Case, physical background and parameters

This is a closure-level numerical probe for the T11 wall-model differentiability path. The solved equation is

`R(x; theta) = x f(y x / max(nu, nu_floor); kappa, b) - u = 0`,

where `x = u_tau`. No ship geometry or experimental drag value is used: the engineering link is that near-wall positive speeds must not inject erroneous roots or parameter gradients into a SUBOFF geometry/wall-coefficient sensitivity calculation.

The fixed field point uses `y=2`, `nu=1e-4`, active `nu_floor=2e-4`, `kappa=0.41`, and `b=5.2`. The predeclared velocity grid is `{1e-12, 1e-18, 1e-24, 1e-30, 1e-40, 1e-100, 1e-300}` for log, Reichardt and Spalding laws: 21 cases in total. The active floor makes the effective viscosity equal to `nu_floor`; separate tests cover the inactive branch.

## 2. Method

The negative control reproduces the pre-fix vectorised field solver: an absolute `1e-12` upper-bracket floor, the production nested Spalding inverse on `[0,60]`, direct Reichardt cancellation, and an absolute-residual-only convergence gate.

The fix has three parts:

1. Composite-law upper brackets scale as `8 sqrt(u nu_eff / y)` so the bracket follows the viscous root as `u -> 0+`.
2. Small-`y+` Reichardt evaluation uses `expm1`; small Spalding targets use the viscous inverse `u+ = y+` only when the scaled damping is below `1e-12`, with matching series derivatives.
3. A relative bisection bracket-width gate certifies the root independently of the absolute residual tolerance.

The evidence binds both the probe and solver source SHA-256 hashes. The reference is an independent Python standard-library scalar bisection. It uses a target-scaled Spalding bracket, stable `expm1`, and a damping series; it does not call the torch solver. AD gradients are compared with central differences of that scalar reference. Thresholds were fixed before running: forward relative error `<=1e-10`, comparable gradient relative error `<=1e-6`, all eight legacy composite cases with `u<=1e-30` must show `>1e-6` error, and `iterations=1` must fail closed.

## 3. Numerical results

| law | max forward relative error | max comparable AD/FD relative error |
|---|---:|---:|
| log | 0.000e+00 | 1.011e-10 |
| reichardt | 0.000e+00 | 7.239e-11 |
| spalding | 4.240e-16 | 7.908e-11 |

- Forward cases: 21.
- Maximum forward relative error: 4.240e-16.
- Maximum comparable gradient relative error: 1.011e-10.
- Legacy extreme false accepts reproduced: 8/8.
- Worst legacy extreme relative error: 3.944e+109.
- `iterations=1` rejected: 3/3 laws.
- Ordinary-speed forward bitwise equal to legacy: 3/3 laws.
- Regression tests: 268 passed across six targeted test files; raw output is in `pytest.txt`.

| legacy law | extreme cases | false accepts (`>1e-6`) | worst relative error |
|---|---:|---:|---:|
| reichardt | 4 | 4/4 | 3.944e+109 |
| spalding | 4 | 4/4 | 3.944e+109 |

The log law is a control: its pure-log small-`u` root approaches a finite non-zero value, so its `u` derivative is not resolvable by FP64 central differences at the smallest speeds. Log-law `y`, `nu_floor`, `kappa`, and `b` gradients remain in the comparison. Composite-law `u`, `y`, and `nu_floor` gradients are compared; their `kappa/b` gradients are instead checked against the analytic viscous-series scaling in the regression tests.

## 4. Figure

Repository evidence is restricted to JSON/TXT/MD, so no binary figure is committed. The machine-readable rows in `results.json` are the figure source: plot `u` versus fixed/legacy relative error on a log-log axis, and plot fixed AD/FD relative error by law. The accompanying progress report embeds a PNG generated from the same JSON.

## 5. Notes and limits

- Exactly zero velocity retains the established zero-output/zero-gradient convention.
- `nu_floor == nu` remains rejected because the hard maximum has no unique derivative.
- The active floor routes the effective-viscosity gradient only to `nu_floor`; the inactive floor gradient is exactly zero.
- The Spalding small-target branch is guarded by both `kappa*y+` and scaled damping, rather than by `y+` alone.
- The relative bracket-width gate turns under-resolved low-speed solves into explicit failures instead of plausible values.
- This probe does not claim WMLES accuracy, grid convergence, full SUBOFF rollout accuracy, or experimental `C_T` agreement.
- No remote or accelerator job was used.

## 6. Error judgment and reference qualification

| quantity | reference qualification | worst error | `<3%`? |
|---|---|---:|---|
| `u_tau` root | independent scalar numerical solve; no experimental reference | 4.240e-16 relative | yes |
| parameter VJP | central difference of the independent scalar solve | 1.011e-10 relative | yes |
| legacy defect reproduction | same independent scalar solve | 8/8 false accepts | not applicable |
| ordinary-speed compatibility | pre-fix vectorised implementation | bitwise equal in 3/3 laws | yes |

All numerical errors above are below 3%. No physical-error percentage is claimed because this task validates a differentiable closure, not a ship-performance prediction. Engineering usability remains pending independent verification and does not replace professional review or sign-off.

## Reproduction

```bash
python3 docs/theme-adapp-1230-1745-27/run.py
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-1745-27_wall_low_speed.py
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1229_2117_11_wall_field_ad.py
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1230_0441_45_spalding_second_order.py
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-0350-31_wall_field_audit.py
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1230_1356_06_spalding_low_speed.py
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1229_1732_31_implicit_wall_ad.py
```
