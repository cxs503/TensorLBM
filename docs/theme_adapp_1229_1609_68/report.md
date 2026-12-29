# DONE — Wall-law AD/FD probe passes 8/8 with max relative error 9.51e-08

## 1. Case introduction

This probe examines the production log-law wall-function helper `tensorlbm.boundary.wall_function_common.compute_u_tau`. The physical quantity of interest is the mean wall shear `mean(u_tau^2)` on a small synthetic near-wall velocity field.

- velocity shape: `[3, 4, 2]`
- velocity range: `0.012` to `0.08`
- wall distance `y_val`: `0.5`
- molecular kinematic viscosity: `1e-05`
- wall law: `log` with `8` Newton iterations
- learnable probes: von Kármán constant `kappa`, log-law offset `b_log`, and effective-viscosity floor `nu_floor`

## 2. Method

The production helper is called unchanged except that its two module-level wall-law constants are temporarily bound to scalar tensors. A context manager restores the original constants in a `finally` block. The effective viscosity is `max(nu, nu_floor)`. Autograd gradients are compared with central differences; FP64 central differences are the common reference for both evaluated dtypes.

The central-difference step is `baseline * eps^(1/3)` in the evaluated dtype, which balances truncation and subtraction roundoff. The predeclared gates are `1e-6` for FP64 and `1e-3` for FP32.

## 3. Results

The probe passed 8/8 comparisons. The maximum AD-versus-FP64-central-difference relative error was `9.509174115142e-08`.

See [table.md](table.md) for every raw row.

## 4. Figure

The progress report embeds a gradient-consistency figure generated from `results.json`. No field cloud is produced because this is a scalar wall-law differentiability probe rather than a flow-field simulation.

## 5. Notes and limitations

- The temporary module-level binding is process-local and intended for single-threaded diagnostic execution, not for a solver hot path.
- A coefficient masked out by the laminar branch has exactly zero gradient; this is expected and is covered by a test.
- An inactive viscosity floor also has exactly zero gradient. The active-floor case is evaluated separately so that a nonzero derivative is measured.
- This run establishes numerical gradient consistency only. It does not validate the wall law against experiments or a resolved flow field.

## 6. Error judgment

- Maximum numerical gradient relative error: `9.509174115142e-08` (`9.509174115142e-06%`).
- Is the numerical gradient error below 3%? **yes**.
- Physical wall-model accuracy versus experiment: **not assessed** because no experimental or resolved-flow reference is part of this probe.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_1609_68_wall_law_grad_probe.py \
  --output docs/theme_adapp_1229_1609_68/results.json
PYTHONPATH=$PWD/src python3 -m pytest -q \
  tests/test_theme_adapp_1229_1609_68_wall_law_grad_probe.py
```

The test command exited 0 with 11 passed and 0 failed.
