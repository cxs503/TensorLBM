# DONE — Implicit WMLES wall-parameter gradients pass 48/48

## 1. Case introduction

This probe examines the implicit WMLES friction-velocity inversion `u = u_tau * f(y * u_tau / nu_eff)`, where `nu_eff = max(nu, nu_floor)`. The physical quantity of interest is the weighted sum of squared wall friction velocities on a synthetic near-wall velocity vector.

| item | value |
|---|---|
| velocity | `[0.03, 0.08, 0.15]` |
| objective weights | `[1.0, 2.0, 3.0]` |
| wall distance | `1.5` |
| inactive-floor baseline | `nu=0.001`, `nu_floor=0.0001` |
| active-floor baseline | `nu=0.0001`, `nu_floor=0.0002` |
| wall laws | `log, spalding, reichardt` |

## 2. Method

The probe delegates its forward value to the production solver; no second root finder is introduced. A custom autograd backward pass differentiates the residual implicit function `R(x; theta) = x f(y x / nu_eff; kappa, B) - u = 0` using `dx/dtheta = -(dR/dtheta)/(dR/dx)`. Spalding's inverse map is differentiated through `y+ = Y(u+)` with analytic partial derivatives.

The experiment also reproduces a pre-existing log-law bracket defect. The old lower bracket `sqrt(u nu / y)` is not a lower bound when the log law lies above the viscous line. The fix uses zero as the lower bracket only for the log law and preserves the composite-law brackets.

Predeclared thresholds: FP64 `1e-06`, FP32 `0.001`. Central differences use `h = abs(baseline) * 1e-05`.

## 3. Results

- Forward bitwise checks: 12/12 PASS.
- Gradient checks: 48/48 PASS.
- Maximum FP64 AD/FD relative error: `6.647352283761236e-11`.
- Maximum FP32 AD/FP64-FD relative error: `1.338630376948768e-07`.
- Legacy log-bracket endpoint failures: 2/3.
- Fixed log-law maximum absolute residual: `1.3877787807814457e-17`.

### Bracket negative control

| quantity | legacy | fixed |
|---|---:|---:|
| max absolute residual | 0.0140159754892 | 1.38777878078e-17 |
| endpoint count | 2 | 0 |

The full gradient table is generated in `table.md` from `results.json`.

## 4. Figure

The progress report embeds a gradient-error comparison generated from `results.json`. No field cloud is produced because this is a scalar wall-law differentiability probe rather than a flow-field simulation.

## 5. Notes and limitations

- The exact tie `nu_floor == nu` is rejected because the hard maximum has no unique derivative there.
- When the floor is active, the `nu` gradient is exactly zero and the `nu_floor` gradient carries the effective-viscosity derivative.
- Reichardt's law has no `B` parameter, so its `B` gradient is exactly zero.
- At exactly zero velocity the root and parameter gradients are zero by convention.
- The probe validates local derivatives of the discrete inversion only. It does not establish wall-model accuracy against experiments or production performance.

## 6. Error judgment

- FP64 maximum numerical gradient relative error: `6.647352283761236e-11`; below 3%: **yes**.
- FP32 maximum numerical gradient relative error: `1.338630376948768e-07`; below 3%: **yes**.
- Physical wall-model error versus experiment: **not assessed** because no experimental reference is part of this probe.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1732_31_implicit_wall_probe.py \
  --output docs/theme_adapp_1229_1732_31/results.json \
  --report docs/theme_adapp_1229_1732_31/report.md \
  --table docs/theme_adapp_1229_1732_31/table.md
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme_adapp_1229_1732_31_implicit_wall_ad.py
```

Completion level: measured for the stated local probe; physical validation not done. Disposition: pending independent review.
