# SUBOFF drag-normalisation gradient repair

Status: implemented and locally tested; independent review pending.

## 1. Case and contract

The differentiable bare-hull drag loss is

`Cd = mean(fx) / (0.5 * rho0 * u_in**2 * pi * (2 * r_over_l * L) * L)`.

When `r_over_l` is optimised, the denominator is part of the computational graph. The pre-fix implementation converted it to a Python float, so autograd returned only the force-numerator derivative. In the sharded path, simply restoring the tensor denominator is insufficient: every rank evaluates the same normalisation and `sharded_backward` sums parameter gradients, so the denominator contribution must be averaged before that sum.

The audit uses a deterministic FP64 GEMM rollout with `L=12.0`, `2` steps, `split` form, and central-difference step `1e-05`. The finite-difference reference perturbs both the geometry and the configuration normalisation.

## 2. Method

1. Evaluate the fixed loss and the legacy detached-normalisation loss from the same rollout graph.
2. Differentiate both with respect to the geometry leaf `r_over_l`.
3. Recompute the total derivative by central difference with `mults={'r_over_l': value}` in both geometry and configuration.
4. Run the same case on two ranks and compare the reduced gradient with the single-process result.
5. Assert forward bitwise equality, fixed-gradient relative error at most `1e-5`, legacy error above `1`, and sharded error at most `1e-9`.

The sharded fix uses an identity-forward autograd branch that divides only the normalisation gradient by the rank count before `sharded_backward` performs its sum. The geometry/force branch is unchanged.

## 3. Results

| Quantity | Value |
|---|---:|
| Forward `Cd` | 34.204666929163849 |
| Legacy forward `Cd` | 34.204666929163849 |
| Mean force | 3.2500452957927282 |
| `r_over_l` | 0.058343057176196034 |
| Legacy AD gradient | 267.73647579948772 |
| Fixed AD gradient | -318.53151536638052 |
| Total-derivative central difference | -318.53152511160943 |
| Normalisation term `-Cd/r_over_l` | -586.26799116586835 |
| Fixed relative error | 3.059424e-08 |
| Legacy relative error | 1.840534e+00 |
| Two-rank gradient | -318.53151536638097 |
| Two-rank relative error vs single | 1.427637e-15 |

Acceptance flags: `{"fixed_relative_error_le_1e-5": true, "forward_bitwise_equal": true, "legacy_relative_error_gt_1": true, "sharded_relative_error_le_1e_9": true}`.

## 4. Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 python3 benchmarks/theme_adapp_1229_1640_95_drag_normalization.py \
  --out docs/evidence/theme_adapp_1229_1640_95/drag_normalization.json --world-size 2 --threads 2
PYTHONPATH=src OMP_NUM_THREADS=2 python3 -m pytest -q \
  tests/test_theme_adapp_1229_1640_95_drag_normalization_gradient.py
```

Raw evidence is in `docs/evidence/theme_adapp_1229_1640_95/`.

## 5. Notes and limitations

- The result covers the bare-hull `r_over_l` axis only; appendage axes unused by the bare hull remain `None`.
- The case is a two-step FP64 micro-rollout, not a converged resistance prediction.
- The legacy gradient is reproduced after the fix by explicitly calling `drag_coefficient` without the tensor denominator; it is not a separate historical binary.
- No spatial field figure is included because the acceptance quantity is a scalar derivative. The progress report includes a gradient comparison chart.

## 6. Error judgement

- Fixed AD vs total-derivative central difference: `3.059424e-08`, therefore **<3%: yes**.
- Legacy AD vs total-derivative central difference: `184.053368%`, therefore **<3%: no**; it also has the wrong sign.
- Two-rank vs single-process fixed gradient: `1.427637e-15`, therefore **<3%: yes**.
- Forward value: bitwise equal (`True`).
