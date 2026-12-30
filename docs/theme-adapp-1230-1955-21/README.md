# AD32 vs FD32 universality and FP32 finite-difference reliability criterion

Residual closure of the AD_APP T04 theme question: *is "AD32 != FD32 under FP32"
universal, and what is the criterion?*  The parent harness
(``examples/theme-adapp-1230-1152-55_ad_fd_harness.py``) computed the raw
AD32 / FD32 / FD64 numbers for five D3Q19 differentiable collision paths but
treated FD32 only as a noise diagnostic.  This module answers the question and
builds a fail-closed gate around the answer.

## Unified interface

Three gradient estimators, one loss `L = sum(f_col * probe)`, five paths
(`mrt_eager`, `mrt_gemm`, `cumulant_eager`, `cumulant_gemm`, `gemm_bgk_step`),
two dtypes, 4x4x4 box (1216 state components + scalar `tau`):

| estimator | what it is |
|---|---|
| `fd64` | centred finite difference in float64 on the same discrete state (ground truth) |
| `fd32` | centred finite difference in float32 (the estimator under test) |
| `AD32` | reverse-mode autograd in float32 (the production gradient) |

## Criterion

First-principles FD subtraction floor: each float32 loss evaluation carries
rounding error of order `eps32 * S` where `S = sum(|f_col * probe|)` is the sum
of absolute loss terms; the centred difference divided by `2h` therefore has a
noise floor

```
noise_floor = eps32 * S / (2h)
```

The reliability ratio is `R = |grad| / noise_floor`.  The criterion (a
*sufficient* condition, predeclared, not fitted):

```
FD32 is reliable  <=>  R >= C,   C = 16.
```

## 4x4x4 results (from `results.json`)

State gradient `f` (1216 components, float32 cases):

| path | AD32 vs FD64 (max rel) | FD32 vs FD64, reliable subset (max rel) | reliable / total | FD32 vs FD64, unreliable subset (max rel) |
|---|---:|---:|---:|---:|
| mrt_eager | 2.68e-07 | 1.62e-04 | 1144 / 1216 | 4.07e-03 |
| mrt_gemm | 2.68e-07 | 1.62e-04 | 1144 / 1216 | 4.07e-03 |
| cumulant_eager | 1.61e-07 | 1.58e-04 | 1142 / 1216 | 5.82e-03 |
| cumulant_gemm | 1.98e-07 | 1.60e-04 | 1147 / 1216 | 6.63e-03 |
| gemm_bgk_step | 1.23e-07 | 2.17e-04 | 1146 / 1216 | 6.90e-03 |

Scalar `tau` gradient (float32 cases):

| path | R = \|tau\| / noise_floor | criterion | AD32 vs FD64 (rel) | FD32 vs FD64 (rel) |
|---|---:|---|---:|---:|
| mrt_eager | 1.26 | unreliable | 9.90e-06 | 2.59e-01 |
| mrt_gemm | 1.26 | unreliable | 9.90e-06 | 2.59e-01 |
| cumulant_eager | 1.33 | unreliable | 1.05e-06 | 3.08e-01 |
| cumulant_gemm | 0.83 | unreliable | 2.25e-04 | 3.11e-02 |
| gemm_bgk_step | 2.35 | unreliable | 2.36e-05 | 1.52e-02 |

`all_gated_pass = True` over 10 cases; `violations = []`.

## Answer to the universality question

1. **AD32 is never the source of the discrepancy.**  AD32 agrees with the FD64
   ground truth to <= 2.68e-07 (f) and <= 2.25e-04 (tau) in all 10 cases, far
   inside the 1e-3 tolerance.  "AD32 != FD32" is therefore not a defect of the
   production gradient.
2. **FD32 is conditionally reliable, and the condition is `R >= C`.**  Where the
   gradient is large relative to the subtraction floor (the state gradient,
   R ~ 590-810 at the max component), FD32 agrees with FD64 to <= 2.17e-04.
   Where the gradient is small (the scalar `tau` gradient, R = 0.83-2.35), FD32
   disagrees with FD64 by 1.52e-02 to 3.08e-01.  So "AD32 != FD32" is
   *universal in the sense that FD32 is unreliable whenever R < C* — it is not
   universal in the sense that AD32 is ever wrong.
3. **Practical rule for mixed-precision AD cross-validation:** trust an FP32
   finite-difference gradient only when `|grad| >= 16 * eps32 * S / (2h)`;
   otherwise cross-validate against the float64 reference (or a step-halved
   Richardson value), never against the FP32 FD.

## Gate (fail-closed)

`validate_bundle` rejects a bundle if any of the following holds:

1. AD32 disagrees with FD64 beyond `rtol = 1e-3` for any component (f or tau)
   in any case (universality invariant);
2. any component the criterion marks *reliable* (`R >= 16`) has FD32 disagreeing
   with FD64 beyond `rtol` (criterion false-positive);
3. the bundle is missing, duplicated, or has the wrong task key.

Tamper controls (in the test): marking an unreliable `tau` as reliable,
inflating the FD32 reliable-subset error, and corrupting the AD32 value are all
rejected.

## Reproduce

```bash
PYTHONPATH=src python3 examples/theme-adapp-1230-1955-21_ad32_fd32_criterion.py --check
PYTHONPATH=src python3 examples/theme-adapp-1230-1955-21_ad32_fd32_criterion.py
PYTHONPATH=src python3 -m pytest tests/test_ad32_fd32_criterion_theme_adapp_1230_1955_21.py -q
```

## Status

Implementation complete, pending independent verification.  No engineering
acceptance is claimed by the developer.  The criterion is a sufficient
condition for FD32 reliability at this scale (4x4x4 D3Q19, `h = 1e-3`); it has
not been re-derived for other grids, steps, or loss structures.
