# Full-step MRT/cumulant AD equivalence

DONE — implementation complete, pending independent verification — 6/6 full-step AD cases within 1e-10

## Selected task

Extend the differentiable GEMM-step gradient-equivalence evidence to the MRT and cumulant full-step chains: compare `f0`, `tau`, soft-geometry radius, and collision-rate gradients over three steps for periodic, soft-solid, and bounded soft-solid cases.

This work serves `infra-for:suboff`. It addresses the pending engineering indicator “optimization-gradient numerical error” on the path to a trustworthy SUBOFF `C_T` optimization loop. It does not claim a physical `C_T` accuracy result.

## 1. Case introduction

The micro-case is a D3Q19 population field on a `19 x 4 x 6 x 8` lattice. The initial state is a uniform equilibrium flow (`rho=1`, `ux=0.05`, `uy=0.01`, `uz=0`) plus deterministic positive off-equilibrium noise of amplitude `0.02`. The relaxation time is `tau=0.83`.

| case | geometry | boundaries | purpose |
|---|---|---|---|
| periodic | none | periodic | isolate collide-stream AD equivalence |
| soft | sphere radius `1.1`, center `(2.0, 2.5, 3.5)`, epsilon `0.45` | periodic | exercise soft collision and bounce-back adjoints |
| bounded | same sphere | equilibrium inlet, copy outlet, free-slip walls | exercise the production closure path |

MRT rates are `s_e=1.19`, `s_eps=1.4`, `s_q=1.2`. Cumulant rates are `omega_b=0.9`, `omega_odd=1.1`, `omega_even=1.2`. All computations use FP64, seed `123`, three steps, and one CPU thread.

## 2. Method

For each collision and case, the same leaf tensors are pushed through:

1. the eager `differentiable_step` with `collide_mrt3d` or `collide_cumulant_d3q19`;
2. `differentiable_step_gemm` with `collision="mrt"` or `collision="cumulant"`.

The scalar loss is the mean squared probe population over all three steps plus the mean squared final population. The experiment compares losses, gradients with respect to `f0`, `tau`, sphere radius, and collision rates, and the `tau` Hessian-vector product. A central finite difference with `epsilon=1e-5` independently checks the discrete `tau` derivative.

The preregistered tolerances are loss relative error `<=1e-12`, gradient and HVP relative error `<=1e-10`, and finite-difference relative error `<=1e-7`.

## 3. Computed results

| collision | case | loss rel. | f0 grad rel. | tau grad rel. | radius grad rel. | active-rate rel. | tau HVP rel. | FD rel. | within tolerance |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| mrt | periodic | 0.000e+00 | 1.500e-15 | 3.788e-14 | nan | 6.432e-13 | 4.643e-15 | 1.566e-08 | True |
| mrt | soft | 1.189e-16 | 8.810e-16 | 2.383e-14 | 4.326e-14 | 3.382e-13 | 2.872e-15 | 4.502e-08 | True |
| mrt | bounded | 1.195e-16 | 1.031e-15 | 6.236e-15 | 2.412e-14 | 2.797e-12 | 5.107e-15 | 3.488e-10 | True |
| cumulant | periodic | 0.000e+00 | 0.000e+00 | 0.000e+00 | nan | 0.000e+00 | 0.000e+00 | 8.895e-08 | True |
| cumulant | soft | 0.000e+00 | 3.043e-16 | 4.290e-16 | 1.826e-14 | 3.584e-16 | 2.157e-16 | 9.981e-08 | True |
| cumulant | bounded | 0.000e+00 | 2.770e-16 | 1.932e-16 | 4.305e-15 | 8.755e-15 | 2.171e-16 | 2.856e-09 | True |

Summary maxima:

| metric | measured maximum | preregistered tolerance |
|---|---:|---:|
| loss relative error | 1.195e-16 | 1e-12 |
| f0 gradient relative error | 1.500e-15 | 1e-10 |
| tau gradient relative error | 3.788e-14 | 1e-10 |
| radius gradient relative error | 4.326e-14 | 1e-10 |
| active collision-rate relative error | 2.797e-12 | 1e-10 |
| tau HVP relative error | 5.107e-15 | 1e-10 |
| finite-difference relative error | 9.981e-08 | 1e-7 |

The one-click command returned exit code 0 and reported `6/6` cases within the preregistered tolerances. The new regression suite reports `28 passed`; the related existing suites report `41 passed`.

## 4. Figures

A repository field cloud is not included because this is a backend AD-equivalence experiment, not a physical flowfield validation. The progress report embeds a two-panel figure: the `f0` gradient-difference field for the bounded MRT case and the measured-error/preregistered-tolerance ratios. The figure is generated from the same experiment functions and is not used as numerical evidence.

## 5. Findings and limitations

- `cumulant.omega_odd` is accepted by the API but is absent from the collision arithmetic. Changing it from `0.7` to `1.3` leaves the loss bitwise equal, and autograd returns no gradient. It is recorded as `WITHHELD`, not as a successful learnable parameter.
- The eager implementation is an internal numerical baseline, not an experimental reference. The finite-difference check is independent only for the discrete derivative; it does not establish physical model validity.
- The experiment is a micro-case. It does not measure SUBOFF drag, grid convergence, turbulence-model error, or engineering `C_T` deviation.
- No production solver code or existing test assertion was changed.

## 6. Error decision

All measured numerical gradient, HVP, loss, and finite-difference errors are below `3%`; the largest finite-difference relative error is `9.981e-08`. Therefore the numerical answer to “是否 <3%” is **yes for this micro-case**.

The physical SUBOFF `C_T` deviation is **not evaluated**, so no engineering “<3%” claim is made. Reference qualification: internal eager AD plus central finite difference of the same discrete loss; no experimental or literature reference is used.

Completion level: **已实测** for the micro numerical equivalence; **未做** for physical SUBOFF accuracy and independent engineering acceptance. Disposition: **待独立复核**.

This numerical software evidence does not replace professional review or statutory approval for ship safety applications.
