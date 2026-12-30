# MRT/cumulant force-objective gradient gate

Generated from `results.json`; every number below is read from the validated payload.
Scope: D3Q19, grid [6, 6, 6], 3 steps, torch.float64, seed 20261229, soft sphere radius 1.0, epsilon 0.35.
The objective is the mean streamwise momentum-exchange force over the rollout.

## Force-history parity: GEMM versus eager

| scenario | collision | GEMM force history | eager force history | max relative difference |
|---|---|---|---|---:|
| periodic | mrt | [0.5479240462001739, 0.342397587398775, 0.3022495094784274] | [0.5479240462001739, 0.342397587398775, 0.3022495094784274] | 0.000e+00 |
| closures | mrt | [0.5495024692029855, 0.35305589537521465, 0.33794827709044517] | [0.5495024692029855, 0.35305589537521465, 0.33794827709044517] | 0.000e+00 |
| periodic | cumulant | [0.5480347709075455, 0.3423197204798317, 0.3040189439798724] | [0.5480347709075455, 0.3423197204798317, 0.3040189439798724] | 0.000e+00 |
| closures | cumulant | [0.5496315345160209, 0.35291444268472055, 0.33915702389005487] | [0.5496315345160209, 0.35291444268472055, 0.33915702389005487] | 0.000e+00 |

## Gradient and AD/FD results

| scenario | collision | direction | GEMM gradient | eager gradient | chain rel | AD/FD rel h=1e-4 | AD/FD rel h=1e-5 |
|---|---|---|---:|---:|---:|---:|---:|
| periodic | mrt | tau | 4.326462542040e-02 | 4.326462542040e-02 | 0.000e+00 | 1.595e-08 | 2.096e-10 |
| periodic | mrt | s_e | -3.556755422561e-03 | -3.556755422561e-03 | 0.000e+00 | 5.029e-10 | 1.829e-09 |
| periodic | mrt | s_eps | -1.138454510276e-03 | -1.138454510276e-03 | 3.809e-16 | 3.403e-10 | 8.142e-09 |
| periodic | mrt | s_q | 8.415003885064e-04 | 8.415003885064e-04 | 2.577e-16 | 1.027e-09 | 3.665e-09 |
| periodic | mrt | s_pi | -2.103616772196e-03 | -2.103616772196e-03 | 4.123e-16 | 1.471e-10 | 1.436e-09 |
| periodic | mrt | radius | 5.978904369856e-01 | 5.978904369856e-01 | 0.000e+00 | 1.659e-09 | 6.335e-11 |
| closures | mrt | tau | 4.597835637215e-02 | 4.597835637215e-02 | 0.000e+00 | 1.567e-08 | 2.429e-10 |
| closures | mrt | s_e | -5.391223519509e-03 | -5.391223519509e-03 | 0.000e+00 | 1.634e-10 | 1.381e-09 |
| closures | mrt | s_eps | -1.048067556395e-03 | -1.048067556395e-03 | 2.069e-16 | 2.246e-10 | 4.013e-09 |
| closures | mrt | radius | 6.331853997592e-01 | 6.331853997592e-01 | 0.000e+00 | 2.008e-09 | 6.159e-11 |
| closures | mrt | inlet | 1.536363539336e+00 | 1.536363539336e+00 | 0.000e+00 | 2.341e-09 | 2.969e-11 |
| periodic | cumulant | tau | 4.384105666103e-02 | 4.384105666103e-02 | 0.000e+00 | 1.584e-08 | 4.197e-10 |
| periodic | cumulant | omega_b | -4.118627724367e-03 | -4.118627724367e-03 | 0.000e+00 | 4.858e-10 | 8.228e-10 |
| periodic | cumulant | omega_even | 7.237845124339e-03 | 7.237845124339e-03 | 1.198e-16 | 1.515e-10 | 9.989e-10 |
| periodic | cumulant | radius | 5.982594711495e-01 | 5.982594711495e-01 | 0.000e+00 | 1.631e-09 | 5.015e-11 |
| closures | cumulant | tau | 4.652498864707e-02 | 4.652498864707e-02 | 0.000e+00 | 1.565e-08 | 3.728e-10 |
| closures | cumulant | omega_b | -5.794413120101e-03 | -5.794413120101e-03 | 0.000e+00 | 2.006e-10 | 2.147e-09 |
| closures | cumulant | omega_even | 7.212829528931e-03 | 7.212829528931e-03 | 1.203e-16 | 1.915e-10 | 2.685e-10 |
| closures | cumulant | radius | 6.332726611815e-01 | 6.332726611815e-01 | 0.000e+00 | 1.978e-09 | 7.594e-11 |
| closures | cumulant | inlet | 1.522040565282e+00 | 1.522040565282e+00 | 0.000e+00 | 2.441e-09 | 1.863e-11 |

## Verdict

- directions: 20; passed: 20; failed: 0
- rollouts: 4; passed: 4; failed: 0
- maximum force-history relative difference: 0.000e+00
- maximum GEMM/eager gradient relative difference: 4.123e-16
- maximum AD/FD relative difference: 1.595e-08
- overall pass: true
- review status: pending_independent_review

## Limits

This is a solver-local numerical consistency gate on a small deterministic case. It does not establish grid convergence, physical drag accuracy, or production-scale performance. The inert D3Q19 cumulant `omega_odd` option is intentionally excluded.
