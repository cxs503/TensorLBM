# Second-order curvature of the differentiable SUBOFF bare-hull drag objective

* tool: `tools/theme-adapp-1230-2146-05_suboff_ad_hessian_probe.py`
* tests: `tests/test_theme_adapp_1230_2146_05_suboff_ad_hessian_probe.py`
* raw evidence: `docs/theme-adapp-1230-2146-05/results.json`
* recomputed gates: `docs/theme-adapp-1230-2146-05/verdict.json`
* generated tables: `docs/theme-adapp-1230-2146-05/report.md`

## 1. Question

The bare-hull shape parameters enter the differentiable drag chain of
`tensorlbm.suboff_ad` as relative variables `x = theta / theta0`
(`r_over_l`, `l_over_d_mult`, `nose_len_mult`, `stern_len_mult`).  First-order AD
against finite differences of that gradient was already measured; the second-order
structure (curvature, conditioning, usable step size) was not.  The probe computes the
Hessian of the discrete objective in `x`, validates it against an independent route, and
closes the loop between a quadratic-model step prediction and forward-only rollouts.

## 2. Configuration

`SuboffAdConfig`: `re = 1000.0`, `u_in = 0.06`, `rho0 = 1.0`,
`epsilon = 0.5`, `solver = gemm`, `form = split`, `init = rest`,
`weight_mode = sdf`, `checkpoint = True`, `wall_method = free-slip`, FP32 state,
FP64 SDF/sigmoid map and backward, CPU.  Cases `(L, n_steps)` = (12, 16), (12, 32), (12, 8), (24, 16), (24, 8), (40, 2).
The short windows keep the cost at container scale; the objective is a transient window
mean, so `J` is not a converged drag coefficient and `n_steps` is far below one
flow-through time at these `L` values.

## 3. Gates and outcome

Predeclared gates passed: 14/19.
Failed predeclared gates: `L12ns16:quadratic_residual_at_vertex`, `L12ns32:quadratic_residual_at_vertex`, `L12ns8:quadratic_residual_at_vertex`, `L24ns8:quadratic_residual_at_vertex`, `L40ns2:quadratic_residual_at_vertex`.
Diagnostic probes passed: 3/12.

| gate (main case `L12ns32`) | observation | threshold | result |
|---|---:|---:|---|
| Hessian symmetry `max|H-H^T| / max|H|` | 8.54e-09 | <= 1e-6 | PASS |
| eigen reconstruction `||V L V^T - H||_F / ||H||_F` | 7.47e-16 | <= 1e-10 | PASS |
| HVP vs central difference of the AD gradient (FP64 state, `h` = 1e-4 and 5e-5, Richardson), worst of 16 entries | 1.07e-05 | <= 1e-3 | PASS |
| FP32-state vs FP64-state Hessian, worst entry | 1.07e-05 | <= 1e-3 | PASS |
| directional curvature along `v_min` from a difference of the gradient (FP64 state) vs `lambda_min` | 1.25e-05 | <= 1e-3 | PASS |
| quadratic-model residual at the steepest-descent vertex | 0.2662 | <= 0.05 | **FAIL** |
| forward-only second difference along each eigenvector, `h` = 0.02 | max diff 0.204 | roundoff bound | **FAIL** (diagnostic) |

## 4. Results

| case | L | n_steps | J0 | ||g|| | lambda_max | lambda_min | cond | alpha* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L12ns16` | 12 | 16 | 13.839 | 11.22 | 20.88 | 0.0565 | 369.5 | 0.538 |
| `L12ns32` | 12 | 32 | 9.4626 | 7.927 | 15.31 | 0.03613 | 423.6 | 0.519 |
| `L12ns8` | 12 | 8 | 19.265 | 15.24 | 27.72 | 0.08991 | 308.3 | 0.55 |
| `L24ns16` | 24 | 16 | 8.0558 | 5.521 | 8.421 | -3.216 | 182.7 | nan |
| `L24ns8` | 24 | 8 | 11.873 | 8.113 | 9.789 | -4.887 | 99.26 | 5.1 |
| `L40ns2` | 40 | 2 | 20.488 | 14.52 | 20.84 | -0.8356 | 176.1 | 0.791 |

Main case (`L12ns32`): `J0 = 9.4625525`, gradient `g = [-6.80428, -4.05174, -0.12404, -0.318359]`,
diagonal curvature `[14.46, 13.49, 0.04133, 0.1789]`, eigenvalues `[15.307, 12.661, 0.16153, 0.036133]`,
condition number `423.6`, smallest-eigenvalue direction `[-0.005122, 0.02073, -0.997, -0.0748]`.

Hessian (`L12ns32`, HVP, FP32 state):

```
 14.4585   1.2384  -0.0442  -0.0556
 1.2384   13.4869   0.2373   0.4809
-0.0442   0.2373   0.0413  -0.0004
-0.0556   0.4809  -0.0004   0.1789
```

FP32 finite-difference step scan of the Hessian (`L12ns32`, reference FP64-state Hessian):

| h | max abs diff | relative |
|---:|---:|---:|
| 0.0003 | 0.04288 | 0.00297 |
| 0.001 | 0.02124 | 0.00147 |
| 0.003 | 0.01803 | 0.00125 |
| 0.01 | 0.1853 | 0.0128 |
| 0.03 | 4.13 | 0.286 |

Volume constraint of the same weight map: `V0 = 43.2815`,
`||dV/dx|| = 48.68`, `max |d2V/dx2| = 86.41`,
volume normal unit vector `[1, -0.9965, -0.03883, -0.1012]`.  `r_over_l` and `l_over_d_mult`
enter the volume with opposite signs, so the volume-preserving tangent direction moves them
together -- the radius-compensating direction of the bare-hull parameterisation.
Tangent curvatures of `P H P`: `[15.22, 0.1817, 0.03843, 1.686e-15]`, condition number on the 3-dimensional tangent space
396, weakest tangent direction `[-0.0133, 0.02797, -0.9992, -0.02353]`
(eigenvalue 0.0384), diagonal curvature ratio max/min
349.9.

Descent closure (`L12ns32`, `d = -g/||g||`, `alpha* = 0.518646`,
`d^T H d = 15.2833`, box bound `|x - 1| <= 0.1`
gives `alpha_box = 0.116495`, `alpha* / alpha_box = 4.452`):

| multiple of alpha_box | alpha | J measured | measured drop | quadratic drop | quadratic residual |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.02912 | 9.23801 | -0.224542 | -0.224371 | 0.000759 |
| 0.5 | 0.05825 | 9.02538 | -0.437171 | -0.43578 | 0.00318 |
| 0.75 | 0.08737 | 8.82357 | -0.638981 | -0.634225 | 0.00744 |
| 1 | 0.1165 | 8.63179 | -0.830766 | -0.819706 | 0.0133 |
| 1.25 | 0.1456 | 8.44587 | -1.01668 | -0.992225 | 0.0241 |
| 1.5 | 0.1747 | 8.26829 | -1.19426 | -1.15178 | 0.0356 |

At the parameter-box bound the quadratic model reproduces the measured drop to
1.3 %; at the unconstrained vertex the residual is
3e+01 %.  The largest box multiple still inside the
5 % residual tolerance is 1.5.

## 5. Findings

F1 (method validation) The reverse-over-reverse Hessian is exact for the discrete objective: it
matches a central difference of the same AD gradient to 1.07e-05
relative (FP64 state, Richardson over `h` = 1e-4 and 5e-5), and the FP32 state used by the
production chain changes the Hessian by at most
1.07e-05 relative to the FP64 state.  Curvature
is therefore FP32-state robust even though a plain FP32 finite difference of the gradient is not:
the step scan puts the usable second-difference step at `h = 1e-3` to `3e-3` (best relative
error 0.00125) while `h = 3e-2` gives 0.286.

F2 (conditioning) The four-parameter problem is ill-conditioned in relative coordinates:
condition number 423.6 at `L12ns32`,
308.3 at `n_steps = 8`,
369.5 at `n_steps = 16`.  The radius-type
parameters (`r_over_l`, `l_over_d_mult`) carry curvature of order 10-30 while the length
parameters are two orders of magnitude flatter (diagonal ratio
349.9); the weakest tangent direction is dominated by
`nose_len_mult` (-0.9992).  Inside the volume-preserving
tangent space the condition number is 396, so a single global
step size cannot serve all four parameters.

F3 (step size, negative result) The predeclared quadratic-vertex gate fails in all five
evaluated cases: the unconstrained steepest-descent vertex lies 4.5 box radii beyond
`|x - 1| <= 0.1` (4e+01 at `L24ns8`), where the measured residual is
3e+01 % (1e+02 % at
`L24ns8`).  A forward-only second difference along the eigenvector at `h = 0.02 / 0.04` departs
from the local HVP eigenvalue (for example `lambda_3 = 0.0361` vs
0.435 in the FP64 state), showing that the curvature itself is only
local to a few percent of parameter change.  Inside the box the quadratic model is accurate
(1.3 % at the bound).

F4 (resolution sensitivity, sign of a curvature) At `L = 24` the `l_over_d_mult` curvature is
negative and stays negative when the window doubles:
`lambda_min = -4.887` (`n_steps = 8`) and
-3.216 (`n_steps = 16`), against
`+13.49` at `L12ns32` and
`-0.8356` at `L40ns2`.  The negative curvature is
confirmed independently by a difference of the AD gradient along the eigenvector:
-4.88716 (FP64 state) vs
-4.8872 (HVP).  The sign of this curvature is
therefore a property of the resolution and window of the transient objective, not a converged
non-convexity of the steady drag; a curvature-informed step must be re-measured at the
resolution of the run it is meant to accelerate.

## 6. What this does and does not say

* Validates a second-order AD route on the production differentiable SUBOFF chain and reports
  the curvature spectrum together with its limits of validity.
* Does not validate drag accuracy: every `J` here is a short transient window mean, not a
  stationary `C_D`, and no experimental reference is involved.
* Does not change the optimiser or any existing module; the probe is additive.
* Engineering usability is not declared here; independent review is required.

## 7. Reproduction

```
PYTHONPATH=src python3 tools/theme-adapp-1230-2146-05_suboff_ad_hessian_probe.py \
    --case-id L12ns32 --L 12 --n-steps 32 \
    --stage grad_hess,constraint,descent,ref_fp64,fd32_scan,eig_check,eig_check_fp64,dir_fd \
    --json docs/theme-adapp-1230-2146-05/results.json
PYTHONPATH=src python3 tools/theme-adapp-1230-2146-05_suboff_ad_hessian_probe.py \
    --check --json docs/theme-adapp-1230-2146-05/results.json \
    --verdict docs/theme-adapp-1230-2146-05/verdict.json \
    --markdown docs/theme-adapp-1230-2146-05/report.md
python3 -m pytest -q tests/test_theme_adapp_1230_2146_05_suboff_ad_hessian_probe.py
```

Stages are independent and merge into the same JSON; the full `L12ns32` case is a few minutes of
CPU time at container scale, the other cases only `grad_hess`, `constraint` and optionally
`descent` / `eig_check`.
