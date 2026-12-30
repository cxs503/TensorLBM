DONE — AD drag normalisation rejects 42/42 invalid inputs; 12/12 valid controls bitwise unchanged

# Differentiable SUBOFF drag-normalisation contract

Status: implemented and locally tested; pending independent review.

## 1. Case and contract

The differentiable bare-hull drag coefficient is

`Cd = fx / (0.5 * rho0 * u_in**2 * pi * (2 * r_over_l * L) * L)`.

`SuboffAdConfig.drag_coefficient` is the common coefficient-conversion point for the single-process AD rollout, the sharded AD rollout, and the shape-optimisation driver.  X238 hardened the non-differentiable fast path but explicitly left this tensor path outside its scope.  The defect was therefore local but shared: non-finite, non-scalar, Boolean, complex, zero, or negative normalisation inputs could silently produce `nan`/`inf` or a finite coefficient with the wrong sign; other inputs raised `TypeError` or `ZeroDivisionError` instead of the documented validation error.

Reference micro-case parameters:

| Parameter | Value |
|---|---:|
| `L` for contract controls | 12.0 |
| `u_in` | 0.06 |
| `rho0` | 1.0 |
| `r_over_l` | 0.0583 |
| `fx` | 2.0 |
| Real rollout `L` / steps / dtype | 4.0 / 1 / float64 |

No experimental SUBOFF data are used.  This task establishes input-contract and numerical-equivalence evidence, not ship-scale `C_T` accuracy.

## 2. Method

1. A verbatim copy of the pre-fix formula classifies 42 predeclared invalid inputs: 35 returned a value and 7 raised a non-contract exception.
2. The production method now validates `fx`, `r_over_l`, `L`, `u_in`, and `rho0` as finite real scalars.  Ratio, length, speed, and density must also be positive.  Tensor checks use detached values only, so valid autograd graphs and the original floating-point operation order are unchanged.
3. 12 valid controls cover Python scalars, FP16/BF16/FP32/FP64 tensors, negative force, default/configured ratio, and tensor-valued physical parameters.  Outputs are compared bitwise with both the legacy formula and an independently written formula.
4. Four analytical derivatives are checked: `dCd/dfx`, `dCd/dr_over_l`, `dCd/du_in`, and `dCd/drho0`.
5. A real `L=4.0`, 1-step FP64 GEMM rollout checks the loss and `r_over_l` gradient against the legacy graph.

Reproduction:

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_2040_26_drag_normalization_probe.py --out docs/theme-adapp-1230-2040-26/results.json
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_2040_26_drag_normalization_probe.py --check docs/theme-adapp-1230-2040-26/results.json
PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1230_2040_26_drag_normalization_contract.py
```

## 3. Results

All numbers below are injected from `results.json`.

| Check | Legacy | Fixed | Gate |
|---|---:|---:|---:|
| Invalid inputs returning a value | 35/42 | 0/42 | reject all |
| Invalid inputs raising off-contract exceptions | 7/42 | 0/42 | `ValueError` only |
| Invalid inputs rejected with `ValueError` | 0/42 | 42/42 | 42/42 |
| Valid controls bitwise unchanged | baseline | 12/12 | 12/12 |
| Analytical gradients passed | n/a | 4/4 | relative error ≤ 1e-12 |
| Real micro-rollout parity | baseline | True | bitwise loss + gradient |

Gradient details:

| Parameter | AD | Analytical | Relative error |
|---|---:|---:|---:|
| fx | 10.532138939969359 | 10.532138939969359 | 0.000e+00 |
| r_over_l | -361.30836843805696 | -361.3083684380569 | 1.573e-16 |
| u_in | -702.1425959979573 | -702.1425959979573 | 0.000e+00 |
| rho0 | -21.064277879938718 | -21.064277879938718 | 0.000e+00 |

Real micro-rollout:

| Quantity | Value |
|---|---:|
| Fixed loss | 116.70750854480009 |
| Legacy loss | 116.70750854480009 |
| Loss bitwise equal | True |
| Fixed gradient | -1715.6304176391902 |
| Legacy gradient | -1715.6304176391902 |
| Gradient relative error | 0.000e+00 |

## 4. Figure disposition

No field cloud or physical comparison curve is included.  This is a backend coefficient-contract task: the exported scientific quantities are scalar losses and derivatives, not velocity, pressure, or geometry fields.  A field plot would add no evidence about fail-closed validation.  The machine-readable tables above and `results.json` are the complete evidence bundle.

## 5. Notes and limitations

- The fix is local to the AD coefficient-conversion point; it does not change the `pi * D * L` normalisation convention.
- `r_over_l=None` retains its documented meaning, "use the configured ratio", and is a valid control rather than an invalid input.
- Zero-dimensional integer tensors are accepted as real scalars; Boolean, complex, and non-scalar tensors are rejected.
- Validation adds detached scalar checks on every call.  Its runtime overhead was not benchmarked in this contract task.
- The micro-rollout is a regression smoke test, not a converged SUBOFF computation.  No experimental-error percentage is claimed.
- No remote CPU or GPU job was used.

## 6. Error judgment

- Valid forward outputs: 12/12 bitwise identical to the legacy formula, so the maximum forward difference is exactly 0.
- Four analytical gradients: maximum relative error 1.573e-16, which is **<3%**.
- Real micro-rollout loss and gradient: relative difference 0.000e+00, which is **<3%**.
- There is no experimental `C_T` reference in this task; therefore engineering accuracy against experiment is **not assessed**, and no "engineering validation passed" claim is made.

Disposition: implementation complete, pending independent review.
