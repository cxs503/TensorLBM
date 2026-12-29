# Wall-parameter AD probe

DONE — 32/32 wall-parameter gradients pass; max FP64 error 4.34384668082e-08, max FP32 error 8.86464509152e-08.

## 1. Case introduction

The probe asks whether four physical/numerical parameters can be differentiated through the production `bfl_wall_function_3d` wall-stress path. Two deterministic one-step cases are used:

| case | grid | boundary branch | purpose |
|---|---|---|---|
| `flat_wall_stress` | 3 x 6 x 8 | wall stress only | closed-form gradient check |
| `sphere_bfl_stress` | 8 x 10 x 12 | interpolated bounce-back plus wall stress | combined-path check |

The inlet speed is 0.05 lattice units. Baseline parameters are `nu=0.0001`, `y_val=0.5`, `wall_shear_activation=0.8`, and `area_weight=1.0`. Both `gradient` and `log` wall laws are evaluated in FP64 and FP32.

## 2. Method

The scalar objective is the streamwise momentum change of the post-wall distribution relative to the input distribution, accumulated in FP64. For each parameter, AD is compared with a central difference at relative step `0.0001`. FP32 AD uses the FP64 central difference as its reference; same-dtype FP32 differences are retained only as a quantisation diagnostic. The flat-wall gradient law also has the independent closed form

`dJ/dnu = -N u A a / y`, `dJ/dy = N nu u A a / y^2`,

`dJ/da = -N nu u A / y`, and `dJ/dA = -N nu u a / y`,

where `N` is the near-wall cell count, `A` the area weight, and `a` the shear activation.

## 3. Results

The cross-product contains 32 rows: 32 pass and 0 fail. Maximum AD-versus-FP64-FD relative errors are 4.34384668082e-08 for FP64 and 8.86464509152e-08 for FP32. Maximum flat-wall analytic relative errors are 0 for FP64 and 3.9736429656e-08 for FP32.

| case | law | dtype | parameter | AD gradient | FP64 FD | relative error | analytic relative error | pass |
|---|---|---|---|---:|---:|---:|---:|---|
| flat_wall_stress | gradient | float64 | nu | -1.92 | -1.92000000898 | 4.67781436396e-09 | 0 | PASS |
| flat_wall_stress | gradient | float32 | nu | -1.92000007629 | -1.92000000898 | 3.50586151061e-08 | 3.9736429656e-08 | PASS |
| flat_wall_stress | gradient | float64 | y_val | 0.000384 | 0.000384000006792 | 1.76882401706e-08 | 0 | PASS |
| flat_wall_stress | gradient | float32 | y_val | 0.000384000013582 | 0.000384000006792 | 1.7682614319e-08 | 3.53708551152e-08 | PASS |
| flat_wall_stress | gradient | float64 | wall_shear_activation | -0.00024 | -0.000240000001123 | 4.67781430704e-09 | 0 | PASS |
| flat_wall_stress | gradient | float32 | wall_shear_activation | -0.000239999993937 | -0.000240000001123 | 2.99399391636e-08 | 2.52621249747e-08 | PASS |
| flat_wall_stress | gradient | float64 | area_weight | -0.000192 | -0.000192000000898 | 4.67781439175e-09 | 0 | PASS |
| flat_wall_stress | gradient | float32 | area_weight | -0.000192000006791 | -0.000192000000898 | 3.0693040558e-08 | 3.53708551152e-08 | PASS |
| flat_wall_stress | log | float64 | nu | -1.04080848465 | -1.04080851437 | 2.85633054766e-08 | n/a | PASS |
| flat_wall_stress | log | float32 | nu | -1.04080855846 | -1.04080851437 | 4.23610876605e-08 | n/a | PASS |
| flat_wall_stress | log | float64 | y_val | 0.000208161696929 | 0.000208161687887 | 4.34384668082e-08 | n/a | PASS |
| flat_wall_stress | log | float32 | y_val | 0.000208161669434 | 0.000208161687887 | 8.86464509152e-08 | n/a | PASS |
| flat_wall_stress | log | float64 | wall_shear_activation | -0.000394124540913 | -0.000394124539255 | 4.20752444244e-09 | n/a | PASS |
| flat_wall_stress | log | float32 | wall_shear_activation | -0.000394124508603 | -0.000394124539255 | 7.77727453627e-08 | n/a | PASS |
| flat_wall_stress | log | float64 | area_weight | -0.00031529963273 | -0.000315299631404 | 4.20752447683e-09 | n/a | PASS |
| flat_wall_stress | log | float32 | area_weight | -0.000315299606882 | -0.000315299631404 | 7.77727455003e-08 | n/a | PASS |
| sphere_bfl_stress | gradient | float64 | nu | -1.93834322326 | -1.93834322482 | 8.02001316951e-10 | n/a | PASS |
| sphere_bfl_stress | gradient | float32 | nu | -1.93834328651 | -1.93834322482 | 3.18301310851e-08 | n/a | PASS |
| sphere_bfl_stress | gradient | float64 | y_val | 0.000387668644652 | 0.000387668648294 | 9.39353707864e-09 | n/a | PASS |
| sphere_bfl_stress | gradient | float32 | y_val | 0.000387668638723 | 0.000387668648294 | 2.4688637301e-08 | n/a | PASS |
| sphere_bfl_stress | gradient | float64 | wall_shear_activation | -0.000242292902908 | -0.000242292903102 | 8.02001192552e-10 | n/a | PASS |
| sphere_bfl_stress | gradient | float32 | wall_shear_activation | -0.000242292910116 | -0.000242292903102 | 2.89472901314e-08 | n/a | PASS |
| sphere_bfl_stress | gradient | float64 | area_weight | -0.000193834322326 | -0.000193834322482 | 8.0200141629e-10 | n/a | PASS |
| sphere_bfl_stress | gradient | float32 | area_weight | -0.000193834319361 | -0.000193834322482 | 1.60971016302e-08 | n/a | PASS |
| sphere_bfl_stress | log | float64 | nu | -1.07520983806 | -1.07520984893 | 1.01134736767e-08 | n/a | PASS |
| sphere_bfl_stress | log | float32 | nu | -1.07520985603 | -1.07520984893 | 6.60361214547e-09 | n/a | PASS |
| sphere_bfl_stress | log | float64 | y_val | 0.000215041967612 | 0.000215041965346 | 1.05378075629e-08 | n/a | PASS |
| sphere_bfl_stress | log | float32 | y_val | 0.000215041975025 | 0.000215041965346 | 4.50115325273e-08 | n/a | PASS |
| sphere_bfl_stress | log | float64 | wall_shear_activation | -0.00037548252137 | -0.00037548252077 | 1.59762201542e-09 | n/a | PASS |
| sphere_bfl_stress | log | float32 | wall_shear_activation | -0.000375482515665 | -0.00037548252077 | 1.35970951094e-08 | n/a | PASS |
| sphere_bfl_stress | log | float64 | area_weight | -0.000300386017096 | -0.000300386016616 | 1.5976220876e-09 | n/a | PASS |
| sphere_bfl_stress | log | float32 | area_weight | -0.000300386018353 | -0.000300386016616 | 5.780524773e-09 | n/a | PASS |


## 4. Figure

![Wall source field and AD/FD error comparison](gradient_comparison.png)

The left panel is the streamwise momentum-source field for the flat-wall gradient-law case. The right panel compares every AD gradient with its independent FP64 central-difference reference. The figure is generated from `results.json` by `tools/theme_adapp_1229_1554_59_render_report.py`.

## 5. Notes and limitations

* The largest same-dtype FP32 difference-quotient error is 0.0704526469404. This is a resolution-limited diagnostic, not the acceptance reference; the FP64 central difference avoids that subtraction loss.
* The probe covers one wall-stress call, not a long-time rollout or an optimised wall parameter. It establishes gradient existence, sign, magnitude, and local agreement only.
* The public wall-function API does not expose the log-law constants as tensor arguments. This probe therefore covers `nu`, `y_val`, shear activation, and area weight; it does not claim differentiability of module-level constants.
* No experimental wall-force reference is used. The analytic reference applies only to the flat-wall gradient law; all other references are numerical derivatives of the same production forward path.

## 6. Error judgment

| quantity | maximum relative error | vs 3% |
|---|---:|---|
| FP64 AD vs FP64 central difference | 4.34384668082e-08 | <3%: yes |
| FP32 AD vs FP64 central difference | 8.86464509152e-08 | <3%: yes |
| FP64 AD vs flat-wall analytic gradient | 0 | <3%: yes |
| FP32 AD vs flat-wall analytic gradient | 3.9736429656e-08 | <3%: yes |

There is no experimental benchmark in this probe, so no experimental error percentage is claimed. The same-dtype FP32 difference diagnostic is 0.0704526469404, which is not <3%, and is explicitly not used as the acceptance reference.

## 7. Reproduction and checks

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1554_59_wall_param_probe.py   --out docs/theme_adapp_1229_1554_59/results.json
PYTHONPATH=src python3 tools/theme_adapp_1229_1554_59_wall_param_probe.py   --out docs/theme_adapp_1229_1554_59/results.json --check
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1554_59_wall_param_probe.py
python3 tools/theme_adapp_1229_1554_59_render_report.py   --results docs/theme_adapp_1229_1554_59/results.json   --out-dir docs/theme_adapp_1229_1554_59
```

Completion level: measured for the stated one-step cases; long-rollout and experimental validation not done. Disposition: pending independent review.
