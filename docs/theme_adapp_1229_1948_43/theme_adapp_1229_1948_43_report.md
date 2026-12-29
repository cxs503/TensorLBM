# Fail-closed wall-law inversion and implicit gradients

## 1. Case and parameters

Wall-modelled LES needs the friction velocity that satisfies `u = u_tau * f(y * u_tau / nu)`.  The historical vectorised solver used a viscous lower bracket for Reichardt, accepted non-finite inputs, and returned a value when the iteration budget or Spalding range was invalid. This study adds a strict companion solver without changing the historical implementation, which remains the negative control.

| item | value |
|---|---:|
| Reichardt grid points | 240 |
| u range | 1e-6 to 1 |
| y values | 0.01, 0.05, 0.2, 1.5, 10 |
| nu values | 1e-5, 1e-4, 1e-3 |
| invalid-input probes | 24 |
| AD/FD rows | 36 |

## 2. Method

The strict solver validates tensor dtype, finiteness, signs, wall-law name, iteration count, and tolerances.  It uses a zero lower bracket for every law, expands the upper bracket, performs FP64 bisection, and rejects a result whose normalized model residual exceeds the declared tolerance after a root-scaled roundoff floor. Spalding roots above the invertible `u+ <= 40` range are rejected.  The differentiable wrapper keeps this strict forward and applies the implicit function theorem in a custom backward.  Central differences use the same discrete forward objective and a relative step of `1e-5`.

## 3. Numerical results

| metric | value | gate | pass |
|---|---:|---:|:---:|
| Reichardt max relative error | 0.000000e+00 | <= 1.0e-09 | True |
| Reichardt max absolute residual | 5.551115e-16 | <= 1.0e-12 | True |
| historical material-error points | 69 / 240 | negative control | n/a |
| invalid inputs rejected | 24 / 24 | all | True |
| low-iteration guards raised | 2 / 2 | all | True |
| Spalding range guard raised | True | true | True |
| AD/FD rows passed | 36 / 36 | all | True |
| max FP64 AD/FD relative error | 1.279378e-10 | <= 1.0e-06 | True |
| max FP32 AD/FD relative error | 6.317406e-08 | <= 1.0e-03 | True |

## Reproduction

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1229_1948_43_wall_law_hardened.py
PYTHONPATH=src python3 tools/theme_adapp_1229_1948_43_wall_law_hardened.py \
  --json docs/theme_adapp_1229_1948_43/theme_adapp_1229_1948_43_results.json \
  --md docs/theme_adapp_1229_1948_43/theme_adapp_1229_1948_43_report.md \
  --figure docs/theme_adapp_1229_1948_43/theme_adapp_1229_1948_43_reichardt_error.png
PYTHONPATH=src python3 tools/theme_adapp_1229_1948_43_wall_law_hardened.py \
  --verify docs/theme_adapp_1229_1948_43/theme_adapp_1229_1948_43_results.json
```

## 4. Figure

![Reichardt inversion error](theme_adapp_1229_1948_43_reichardt_error.png)

The historical solver has material errors where its viscous lower bracket lies above the Reichardt root; the strict solver stays at roundoff level across the same grid.

## 5. Notes and limitations

- The strict log branch evaluates the unclamped law for positive `y+`, keeping the forward residual and implicit backward on the same equation.
- The exact-zero convention `u_tau(0)=0` and zero gradients at `u=0` are preserved for compatibility.  For the pure log law this is a convention, not the one-sided `u -> 0+` limit; the pure log law is not physically valid in the viscous sublayer.
- The evidence covers local inversion and first-order derivatives only. It does not claim physical flow accuracy, grid convergence, long-time stability, second-order AD, distributed execution, or accelerator performance.
- The historical solver is intentionally unchanged so existing audit evidence and negative controls remain reproducible.

## 6. Error judgment

Reichardt inversion maximum relative error is 0.000000e+00; FP64 AD/FD maximum relative error is 1.279378e-10; FP32 AD/FD maximum relative error is 6.317406e-08. Each is explicitly **<3%** against its numerical reference.  No physical reference is applicable to this solver-contract study, so no physical accuracy claim is made.

Review status: pending independent review.
