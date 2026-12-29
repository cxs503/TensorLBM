DONE — Broadcastable wall-law field AD passes 6 forward cases and 24 invalid-input gates

# Broadcastable wall-law parameter-field AD

## 1. Case, geometry and parameters

This task extends the T11 wall-model differentiability probe from scalar coefficients to fields. The physical closure is the implicit wall-law inversion

`R(x; theta) = x f(y x / max(nu, nu_floor); kappa, b) - u = 0`,

where `x = u_tau`. The fixed test field is 2x3 with non-uniform `u`, `y`, `nu`, `nu_floor`, `kappa` and `b`; `y` has shape 2x1 and is broadcast across three columns. The velocity range is 0.03–0.20, wall distance is 1.0–1.5, molecular viscosity is 8e-5–1.5e-3, the floor is 2e-4 or 4e-4, `kappa` is 0.39–0.43 and `b` is 5.0–5.4. Log, Spalding and Reichardt laws are each run with fully active and fully inactive viscosity floors.

## 2. Method

The new `differentiable_solve_u_tau_field` evaluates a strict FP64 bracketed bisection and differentiates the root with the implicit function theorem. Parameter tensors are broadcast to the velocity field before the custom autograd node; PyTorch therefore reduces scalar-parameter gradients over the field. The forward reference is an independent scalar bisection using the scalar wall-law evaluator. Gradient references are elementwise central differences evaluated in one batched forward solve. Thresholds were fixed before running: forward relative error <=1e-9, FP64 AD/FD relative error <=1e-6, FP32 AD/FP64-FD relative error <=1e-3, and broadcast-reduction relative error <=1e-12.

## 3. Numerical results

| law | floor case | forward rel err | FP64 AD/FD rel err | FP32 AD/FP64-FD rel err |
|---|---|---:|---:|---:|
| log | inactive_floor | 0.000e+00 | 9.287e-10 | 1.174e-07 |
| log | active_floor | 0.000e+00 | 1.031e-09 | 1.324e-07 |
| spalding | inactive_floor | 2.493e-16 | 5.052e-09 | 8.373e-08 |
| spalding | active_floor | 2.951e-16 | 3.137e-09 | 7.785e-08 |
| reichardt | inactive_floor | 0.000e+00 | 2.195e-09 | 1.060e-07 |
| reichardt | active_floor | 0.000e+00 | 3.001e-09 | 8.342e-08 |

- Forward cases: 6.
- Maximum forward relative error: 2.951e-16.
- Maximum FP64 AD/FD relative error: 5.052e-09.
- Maximum FP32 AD/FP64-FD relative error: 1.324e-07.
- Maximum broadcast-reduction relative error: 0.000e+00.
- Invalid inputs rejected: 24/24.
- Zero-velocity output and gradients exactly zero: True.
- Overall gate: PASS.

## 4. Figure

The repository evidence is restricted to JSON/TXT/MD, so no binary figure is committed. The accompanying progress report embeds a two-panel PNG generated from the same JSON: the three wall-law `u_tau` fields for the active-floor case and the FP64 AD/FD relative-error comparison. The machine-readable source is `results.json`; the rendered table is `results.table.md`.

## 5. Notes and limits

- Exactly zero tangential velocity uses the established zero-output/zero-gradient convention; the velocity derivative is singular there physically.
- `nu_floor == nu` is rejected elementwise because the maximum has no unique derivative.
- The viscosity floor is a hard maximum: the inactive floor gradient and the active molecular-viscosity gradient are exactly zero.
- Spalding requests beyond the invertible `u+ <= 40` range are rejected rather than saturated.
- This is a closure-level AD probe on a 2x3 field. It does not claim production WMLES accuracy, wall-resolved grid convergence, or integration into a full SUBOFF rollout.
- No physical experimental baseline is used; all error judgments below are numerical reference errors.

## 6. Error judgment

| quantity | reference | worst error | <3%? |
|---|---|---:|---|
| `u_tau` field | independent scalar bisection | 2.951e-16 relative | yes |
| FP64 parameter VJP | central difference | 5.052e-09 relative | yes |
| FP32 parameter VJP | FP64 central difference | 1.324e-07 relative | yes |
| scalar broadcast gradient | explicit field-gradient sum | 0.000e+00 relative | yes |

All numerical errors are below 3%. No physical-error percentage is claimed because this task validates a differentiable closure rather than a ship-performance prediction.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_2117_11_wall_field_probe.py \
  --output docs/theme_adapp_1229_2117_11/results.json \
  --markdown docs/theme_adapp_1229_2117_11/results.table.md
PYTHONPATH=src python3 tools/theme_adapp_1229_2117_11_wall_field_probe.py \
  --check --output docs/theme_adapp_1229_2117_11/results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1229_2117_11_wall_field_ad.py
```

Regression checks: 88/88 existing implicit-wall AD tests and 78/78 existing hardened-wall-law tests passed. Independent review: pending.
