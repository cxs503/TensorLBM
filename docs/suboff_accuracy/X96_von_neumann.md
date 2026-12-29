# X96 - period-2 force mode: exact von Neumann stability of the production D3Q19 kernels

Scope: linear stability of the four collision kernels called by the production SUBOFF
wall-model LES path, plus seeded periodic micro-simulations of the same production
functions and a container-scale production smoke. No hull C_T is claimed, no experimental
reference value is used, no remote job was run. Status: pending independent review.

## 1. Object and method

- Analysed operators: `collide_bgk_d3q19`, `collide_smagorinsky_bgk3d`, `collide_mrt3d`
  (rates s_e=1.19, s_eps=1.4, s_q=1.2, s_pi=s_e, cubic 1) and `collide_cumulant_d3q19`,
  all imported from the production modules.
- Jacobian `J = d(collide)/df` at the uniform state rho=1, u=(0.06,0,0) by central
  differences of the production function itself (step 1e-6); for BGK and MRT it is
  cross-checked against the closed-form Jacobian.
- For every wavevector of the 80x32x32 ladder grid the amplification matrix
  `A(k) = diag(exp(-i k.c)) J` is formed and its eigenvalues are computed; the trivial
  k=0 conserved modes are excluded from the maximum.
- The dominant eigenmode is then seeded into the production collide+stream loop on a
  16x8x8 periodic box and the measured per-step factor is compared with the prediction.

## 2. Viscosity-floor ladder (grid 80x32x32, u=0.06)

| kernel | nu | tau | max abs lambda | growth per step | dominant k index | phase (rad) | unstable eigenvalues | Nyquist k=(pi,0,0) abs | slow alternating modes |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| bgk | 1.0e-03 | 0.50300 | 1.000000000 | +1.616e-11 | [40, 0, 0] | +3.1416 | 0 | 1.000000000016 | 1 |
| bgk | 5.0e-04 | 0.50150 | 1.000000000 | +1.392e-11 | [40, 0, 0] | -3.1416 | 0 | 1.000000000014 | 7 |
| bgk | 2.5e-04 | 0.50075 | 1.000000000 | +2.368e-11 | [40, 0, 0] | +3.1416 | 0 | 1.000000000024 | 7 |
| bgk_smag | 1.0e-03 | 0.50300 | 1.000000000 | +1.393e-11 | [40, 0, 0] | -3.1416 | 0 | 1.000000000014 | 1 |
| bgk_smag | 5.0e-04 | 0.50150 | 1.000000000 | +2.063e-11 | [40, 0, 0] | -3.1416 | 0 | 1.000000000021 | 7 |
| bgk_smag | 2.5e-04 | 0.50075 | 1.000000000 | +1.476e-11 | [40, 0, 0] | -3.1416 | 0 | 1.000000000015 | 7 |
| mrt | 1.0e-03 | 0.50300 | 1.003944579 | +3.945e-03 | [10, 7, 7] | -0.0459 | 253 | 0.999999999998 | 1 |
| mrt | 5.0e-04 | 0.50150 | 1.006951108 | +6.951e-03 | [10, 8, 8] | -0.0435 | 965 | 1.000000000002 | 2 |
| mrt | 2.5e-04 | 0.50075 | 1.008685271 | +8.685e-03 | [10, 8, 8] | -0.0436 | 1542 | 1.000000000000 | 2 |
| cumulant | 1.0e-03 | 0.50300 | 1.000000000 | +1.104e-11 | [40, 0, 0] | -3.1416 | 0 | 1.000000000011 | 1 |
| cumulant | 5.0e-04 | 0.50150 | 1.002566109 | +2.566e-03 | [28, 0, 0] | -0.1027 | 301 | 1.000000000011 | 2 |
| cumulant | 2.5e-04 | 0.50075 | 1.004386234 | +4.386e-03 | [29, 0, 0] | -0.1008 | 516 | 1.000000000007 | 2 |

Finite-difference Jacobian versus closed form (BGK, MRT): bgk nu=1.0e-03: 6.18e-11, bgk nu=5.0e-04: 5.80e-11, bgk nu=2.5e-04: 8.23e-11, mrt nu=1.0e-03: 9.98e-11, mrt nu=5.0e-04: 9.98e-11, mrt nu=2.5e-04: 9.98e-11.
Wedge versus full-grid spectrum: absolute difference 0.00e+00.
BGK ghost factor |1-1/tau| at nu=5e-4: 0.994017946162.

## 3. Relaxation-time map (grid 80x32x32, u=0.06)

| kernel | tau | nu | growth per step | dominant k index | unstable eigenvalues |
|---|---:|---:|---:|---|---:|
| bgk | 0.50040 | 1.33e-04 | +1.591e-11 | [40, 0, 0] | 0 |
| bgk | 0.50075 | 2.50e-04 | +2.368e-11 | [40, 0, 0] | 0 |
| bgk | 0.50150 | 5.00e-04 | +1.392e-11 | [40, 0, 0] | 0 |
| bgk | 0.50300 | 1.00e-03 | +1.616e-11 | [40, 0, 0] | 0 |
| bgk | 0.51000 | 3.33e-03 | +1.591e-11 | [40, 0, 0] | 0 |
| bgk | 0.52000 | 6.67e-03 | +2.116e-11 | [40, 0, 0] | 0 |
| bgk | 0.55000 | 1.67e-02 | +1.400e-11 | [40, 0, 0] | 0 |
| bgk | 0.60000 | 3.33e-02 | +1.524e-11 | [40, 0, 0] | 0 |
| bgk | 0.80000 | 1.00e-01 | +9.819e-12 | [40, 0, 0] | 0 |
| bgk | 1.00000 | 1.67e-01 | +8.323e-12 | [40, 0, 0] | 0 |
| bgk_smag | 0.50040 | 1.33e-04 | +2.354e-11 | [40, 0, 0] | 0 |
| bgk_smag | 0.50075 | 2.50e-04 | +1.476e-11 | [40, 0, 0] | 0 |
| bgk_smag | 0.50150 | 5.00e-04 | +2.063e-11 | [40, 0, 0] | 0 |
| bgk_smag | 0.50300 | 1.00e-03 | +1.393e-11 | [40, 0, 0] | 0 |
| bgk_smag | 0.51000 | 3.33e-03 | +1.846e-11 | [40, 0, 0] | 0 |
| bgk_smag | 0.52000 | 6.67e-03 | +1.559e-11 | [40, 0, 0] | 0 |
| bgk_smag | 0.55000 | 1.67e-02 | +1.744e-11 | [40, 0, 0] | 0 |
| bgk_smag | 0.60000 | 3.33e-02 | +1.089e-11 | [40, 0, 0] | 0 |
| bgk_smag | 0.80000 | 1.00e-01 | +6.305e-12 | [0, 16, 0] | 0 |
| bgk_smag | 1.00000 | 1.67e-01 | +6.424e-12 | [40, 0, 0] | 0 |
| mrt | 0.50040 | 1.33e-04 | +9.496e-03 | [10, 8, 8] | 1885 |
| mrt | 0.50075 | 2.50e-04 | +8.685e-03 | [10, 8, 8] | 1542 |
| mrt | 0.50150 | 5.00e-04 | +6.951e-03 | [10, 8, 8] | 965 |
| mrt | 0.50300 | 1.00e-03 | +3.945e-03 | [10, 7, 7] | 253 |
| mrt | 0.51000 | 3.33e-03 | +2.945e-12 | [0, 16, 0] | 0 |
| mrt | 0.52000 | 6.67e-03 | +2.224e-12 | [0, 16, 0] | 0 |
| mrt | 0.55000 | 1.67e-02 | +3.875e-12 | [40, 0, 0] | 0 |
| mrt | 0.60000 | 3.33e-02 | +4.014e-12 | [0, 16, 0] | 0 |
| mrt | 0.80000 | 1.00e-01 | +5.092e-12 | [40, 0, 0] | 0 |
| mrt | 1.00000 | 1.67e-01 | +1.882e-12 | [0, 16, 0] | 0 |
| cumulant | 0.50040 | 1.33e-04 | +5.299e-03 | [30, 4, 0] | 685 |
| cumulant | 0.50075 | 2.50e-04 | +4.386e-03 | [29, 0, 0] | 516 |
| cumulant | 0.50150 | 5.00e-04 | +2.566e-03 | [28, 0, 0] | 301 |
| cumulant | 0.50300 | 1.00e-03 | +1.104e-11 | [40, 0, 0] | 0 |
| cumulant | 0.51000 | 3.33e-03 | +8.978e-12 | [40, 0, 0] | 0 |
| cumulant | 0.52000 | 6.67e-03 | +5.676e-12 | [0, 16, 0] | 0 |
| cumulant | 0.55000 | 1.67e-02 | +7.001e-12 | [40, 0, 0] | 0 |
| cumulant | 0.60000 | 3.33e-02 | +9.925e-12 | [40, 0, 0] | 0 |
| cumulant | 0.80000 | 1.00e-01 | +1.353e-11 | [40, 0, 0] | 0 |
| cumulant | 1.00000 | 1.67e-01 | +9.271e-12 | [40, 0, 0] | 0 |

## 4. Velocity map (grid 80x32x32)

| kernel | tau | u | growth per step | dominant k index | phase (rad) |
|---|---:|---:|---:|---|---:|
| bgk | 0.5015 | 0.02 | +3.419e-12 | [40, 0, 0] | -3.1416 |
| bgk | 0.5015 | 0.04 | +7.213e-12 | [0, 16, 0] | -3.1416 |
| bgk | 0.5015 | 0.06 | +1.392e-11 | [40, 0, 0] | -3.1416 |
| bgk | 0.5015 | 0.08 | +3.175e-11 | [40, 0, 0] | -3.1416 |
| bgk | 0.5015 | 0.10 | +6.233e-12 | [0, 16, 0] | -3.1416 |
| bgk | 0.5030 | 0.02 | -4.672e-12 | [40, 0, 0] | +3.1416 |
| bgk | 0.5030 | 0.04 | +4.281e-12 | [40, 0, 0] | -3.1416 |
| bgk | 0.5030 | 0.06 | +1.616e-11 | [40, 0, 0] | +3.1416 |
| bgk | 0.5030 | 0.08 | +3.495e-11 | [40, 0, 0] | -3.1416 |
| bgk | 0.5030 | 0.10 | +3.415e-12 | [0, 16, 0] | -3.1416 |
| mrt | 0.5015 | 0.02 | +4.949e-03 | [9, 8, 8] | -0.0138 |
| mrt | 0.5015 | 0.04 | +5.674e-03 | [9, 8, 8] | -0.0275 |
| mrt | 0.5015 | 0.06 | +6.951e-03 | [10, 8, 8] | -0.0435 |
| mrt | 0.5015 | 0.08 | +8.865e-03 | [10, 8, 8] | -0.0578 |
| mrt | 0.5015 | 0.10 | +1.336e-02 | [29, 0, 0] | -0.1664 |
| mrt | 0.5030 | 0.02 | +2.181e-03 | [10, 7, 7] | -0.0154 |
| mrt | 0.5030 | 0.04 | +2.844e-03 | [10, 7, 7] | -0.0307 |
| mrt | 0.5030 | 0.06 | +3.945e-03 | [10, 7, 7] | -0.0459 |
| mrt | 0.5030 | 0.08 | +5.703e-03 | [11, 7, 7] | -0.0648 |
| mrt | 0.5030 | 0.10 | +9.697e-03 | [29, 0, 0] | -0.1665 |
| cumulant | 0.5015 | 0.02 | -4.750e-13 | [40, 0, 0] | -3.1416 |
| cumulant | 0.5015 | 0.04 | +2.952e-12 | [0, 16, 0] | +3.1416 |
| cumulant | 0.5015 | 0.06 | +2.566e-03 | [28, 0, 0] | -0.1027 |
| cumulant | 0.5015 | 0.08 | +7.319e-03 | [29, 0, 0] | -0.1338 |
| cumulant | 0.5015 | 0.10 | +1.336e-02 | [29, 16, 0] | +2.9752 |
| cumulant | 0.5030 | 0.02 | -4.768e-13 | [40, 0, 0] | -3.1416 |
| cumulant | 0.5030 | 0.04 | +2.948e-12 | [0, 16, 0] | +3.1416 |
| cumulant | 0.5030 | 0.06 | +9.508e-12 | [40, 0, 0] | -3.1416 |
| cumulant | 0.5030 | 0.08 | +3.764e-03 | [28, 0, 0] | -0.1364 |
| cumulant | 0.5030 | 0.10 | +9.697e-03 | [29, 16, 0] | +2.9751 |

## 5. Seeded validation on a 16x8x8 periodic box

| kernel | tau | u | k index | predicted rate | measured rate | abs error | predicted phase | measured phase | phase difference | sign alternation | one-step residual |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bgk | 0.50300 | 0.06 | [8, 0, 0] | +0.000000 | -0.000000 | 1.62e-11 | +3.1416 | +3.1416 | 0.00e+00 | 1.00 | 4.65e-05 |
| bgk | 0.50150 | 0.06 | [8, 0, 0] | +0.000000 | -0.000000 | 1.39e-11 | +3.1416 | +3.1416 | 0.00e+00 | 1.00 | 4.67e-05 |
| bgk | 0.50075 | 0.06 | [8, 0, 0] | +0.000000 | -0.000000 | 2.37e-11 | +3.1416 | +3.1416 | 0.00e+00 | 1.00 | 4.67e-05 |
| bgk_smag | 0.50300 | 0.06 | [8, 0, 0] | +0.000000 | -0.000000 | 1.41e-11 | +3.1416 | +3.1416 | 0.00e+00 | 1.00 | 4.65e-05 |
| bgk_smag | 0.50150 | 0.06 | [8, 0, 0] | +0.000000 | -0.000000 | 2.12e-11 | +3.1416 | +3.1416 | 0.00e+00 | 1.00 | 4.67e-05 |
| bgk_smag | 0.50075 | 0.06 | [8, 0, 0] | +0.000000 | -0.000000 | 1.53e-11 | +3.1416 | +3.1416 | 0.00e+00 | 1.00 | 4.67e-05 |
| mrt | 0.50300 | 0.06 | [2, 2, 2] | +0.003492 | +0.003492 | 7.36e-11 | -0.0435 | -0.0435 | 1.63e-11 | n/a | 1.78e-05 |
| mrt | 0.50150 | 0.06 | [2, 2, 2] | +0.006927 | +0.006927 | 6.60e-10 | -0.0435 | -0.0435 | 1.89e-10 | n/a | 1.79e-05 |
| mrt | 0.50075 | 0.06 | [2, 2, 2] | +0.008648 | +0.008648 | 2.05e-09 | -0.0436 | -0.0436 | 6.18e-10 | n/a | 1.79e-05 |
| cumulant | 0.50300 | 0.06 | [8, 0, 0] | +0.000000 | -0.000000 | 1.11e-11 | +3.1416 | +3.1416 | 0.00e+00 | 1.00 | 3.25e-05 |
| cumulant | 0.50150 | 0.06 | [6, 0, 0] | +0.002375 | +0.002374 | 1.27e-06 | -0.0979 | -0.0979 | 4.11e-08 | n/a | 1.70e-05 |
| cumulant | 0.50075 | 0.06 | [6, 1, 0] | +0.004356 | +0.004354 | 2.47e-06 | -0.0959 | -0.0959 | 6.46e-08 | n/a | 1.67e-05 |
| mrt | 0.50150 | 0.00 | [4, 2, 1] | +0.005053 | +0.005053 | 1.49e-12 | +0.0000 | -0.0000 | 7.92e-13 | n/a | 1.84e-06 |
| cumulant | 0.50150 | 0.10 | [6, 4, 0] | +0.013225 | +0.013225 | 6.99e-11 | +2.9803 | +2.9803 | 2.24e-10 | n/a | 1.68e-06 |

## 6. Smagorinsky closure and the neutral mode (tau=0.5015, u=0.06)

| kernel | seed amplitude | measured rate | sign alternation |
|---|---:|---:|---:|
| bgk | 1e-06 | -9.429e-15 | 1.00 |
| bgk | 1e-04 | +5.713e-12 | 1.00 |
| bgk | 1e-03 | +5.701e-10 | 1.00 |
| bgk_smag | 1e-06 | -9.429e-15 | 1.00 |
| bgk_smag | 1e-04 | +5.710e-12 | 1.00 |
| bgk_smag | 1e-03 | +5.691e-10 | 1.00 |

## 7. Which production component damps the neutral period-2 mode

Periodic 16x8x8 box, seed amplitude 1e-4, sponge width 2, maximum strength 0.2; the rate is fitted over the first half of the run.

| kernel | variant | rate per step | amplitude last | sign alternation | limiter fraction |
|---|---|---:|---:|---:|---:|
| bgk | collide_stream | +9.2698e-12 | 1.0000 | 1.00 | 0.0e+00 |
| bgk | limiter | +9.2698e-12 | 1.0000 | 1.00 | 0.0e+00 |
| bgk | sponge | -2.1752e-02 | 0.0000 | 0.99 | 0.0e+00 |
| bgk | sponge_tenth | -1.1892e-02 | 0.0063 | 1.00 | 0.0e+00 |
| bgk | solid | -6.2036e-04 | 0.8799 | 1.00 | 0.0e+00 |
| bgk | limiter+sponge_tenth+solid | -1.2365e-02 | 0.0925 | 1.00 | 0.0e+00 |
| mrt | collide_stream | +5.5752e-12 | 1.0000 | 1.00 | 0.0e+00 |
| mrt | limiter | +5.5752e-12 | 1.0000 | 1.00 | 0.0e+00 |
| mrt | sponge | -2.5990e-02 | 0.0000 | 1.00 | 0.0e+00 |
| mrt | sponge_tenth | -8.6369e-03 | 0.0582 | 1.00 | 0.0e+00 |
| mrt | solid | -6.4847e-04 | 0.8179 | 1.00 | 0.0e+00 |
| mrt | limiter+sponge_tenth+solid | -1.1754e-02 | 0.0199 | 1.00 | 0.0e+00 |

## 8. Production-path micro smoke (32x16x16, hull length 16, 400 steps)

| kernel | nu | mean ct_cv (not a valid C_T) | period-2 relative amplitude per 100-step block | tail mean | limiter fraction | wall s |
|---|---:|---:|---|---:|---:|---:|
| bgk | 5.0e-04 | +0.05979 | 0.0745, 0.0109, 0.0103, 0.1181 | 0.0464 | 0.0e+00 | 39.5 |
| bgk_smag | 5.0e-04 | +0.05571 | 0.0740, 0.0122, 0.0069, 0.1930 | 0.0707 | 0.0e+00 | 40.4 |
| mrt | 5.0e-04 | +0.01650 | 0.0041, 0.0003, 0.0000, 0.0000 | 0.0001 | 0.0e+00 | 38.9 |
| cumulant | 5.0e-04 | +0.01838 | 0.0042, 0.0007, 0.0001, 0.0000 | 0.0003 | 0.0e+00 | 33.1 |

The smoke runs are 400-step transients: they do not satisfy the stationarity triple and
no C_T is claimed from them. Only the period-2 read-out is used.

## 9. Adjudication of the pre-registered predictions (prereg/X96.json)

| id | prediction | verdict | evidence |
|---|---|---|---|
| P1 | BGK growth > 0 at nu=5e-4 and 2.5e-4 | FAIL | growth +1.392e-11 and +2.368e-11 (finite-difference noise floor 1e-9) |
| P1b | BGK growth at nu=5e-4 in [1e-4, 5e-3] | FAIL | +1.392e-11 |
| P1c | BGK marginal at nu=1e-3 (|growth| <= 1e-3) | PASS | +1.616e-11 |
| P2 | MRT and cumulant growth < 0 at all three viscosities | FAIL | MRT +3.945e-03, +6.951e-03, +8.685e-03; cumulant +1.104e-11, +2.566e-03, +4.386e-03 |
| P2b | MRT and cumulant Nyquist half-zone max <= 0.99 | FAIL | MRT 1.003589, 1.006951, 1.008685; cumulant 1.000000, 1.002566, 1.004386 |
| P3 | dominant BGK mode at nu=5e-4 is period-2 (phase within 0.3 rad of pi) | PASS | phase -3.1416 at k index [40, 0, 0] |
| P4 | seeded rate reproduces ln|lambda| within 1 % for the linear kernels | PASS | largest absolute error 2.47e-06 |
| P5 | ghost factor 1/(6 nu) reproduced to 1e-12 | PASS | 0.994017946162 |
| F4 | falsification condition 4 (no kernel ordering in the production smoke) | not triggered | tail period-2 amplitude BGK/BGK-Smag versus MRT/cumulant |

## 10. What the exact spectrum shows

1. Every kernel has an exactly neutral period-2 mode at k=(pi,0,0): the eigenvalue is -1
   (|lambda| = 1; largest |growth| over the ladder 2.4e-11 with the finite-difference
   Jacobian and 6.7e-16 with the closed-form BGK/MRT Jacobians). Its eigenvector is a
   local equilibrium perturbation (non-equilibrium part zero to machine precision) carried
   only by the populations with odd x-velocity, so no collision operator that relaxes toward
   the equilibrium can damp it and the Smagorinsky closure is blind to it.
2. BGK and BGK-Smagorinsky have no growing wavevector at any relaxation time of the map;
   they are marginal, not unstable. At nu=5e-4 their Nyquist spectrum contains
   19 slowly decaying modes (7 alternating in sign), against
   4 (2) for MRT and 4 (2) for the cumulant kernel.
3. MRT is linearly unstable for tau <= 0.50300 at u=0.06 (growth +3.945e-03 to +9.496e-03 per step, phase -0.0436 rad per step at the dominant wavevector) and marginal for tau >= 0.51000.
4. CUMULANT is linearly unstable for tau <= 0.50150 at u=0.06 (growth +2.566e-03 to +5.299e-03 per step, phase -0.0959 rad per step at the dominant wavevector) and marginal for tau >= 0.50300.
5. Both instabilities are confirmed by seeded simulations of the production functions
   (section 5).
6. In the production loop the neutral mode is damped only by the equilibrium-difference
   sponge and, weakly, by scattering off a solid block; the positivity limiter does not
   touch it (limited fraction zero).

## 11. Interpretation, limits and what is not claimed

- The pre-registered sign predictions are falsified: BGK is not linearly unstable at the
   ladder viscosities and MRT/cumulant are not stable. The mechanism behind the sustained
   period-2 force oscillation is instead the neutral Nyquist mode plus, for BGK, the large
   slowly decaying Nyquist subspace. That refined statement is post hoc and is supported
   only by the correlation with the production smoke and with the X81 probe ordering
   (BGK/BGK-Smag sustain the period-2 component, MRT/cumulant suppress it). It is not a
   validated causal model.
- The uniform-state analysis does not contain the hull, the wall model, the inlet/outlet
   boundary conditions or the limiter; the production smoke is a 400-step transient on a
   32x16x16 grid and is not a stationarity assessment.
- The finite-difference Jacobian has an absolute error of about 1e-10, which is why
   neutral modes are quoted as |growth| < 1e-9; the closed-form BGK and MRT Jacobians
   agree with it to 1e-10 and give |growth| < 1e-14.
- No C_T, no experimental comparison and no remote job are part of this lane.

## 12. Reproduction

```
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py ladder --out docs/suboff_accuracy/X96_ladder.json
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py maps --which tau --out docs/suboff_accuracy/X96_tau_map.json
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py maps --which velocity --out docs/suboff_accuracy/X96_velocity_map.json
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py seeded --out docs/suboff_accuracy/X96_seeded.json
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py smagorinsky --out docs/suboff_accuracy/X96_smagorinsky.json
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py components --out docs/suboff_accuracy/X96_components.json
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py smoke --out docs/suboff_accuracy/X96_production_smoke.json --steps 400
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_von_neumann.py check --dir docs/suboff_accuracy
PYTHONPATH=$PWD/src python -m pytest tools/suboff_accuracy/x96_test_von_neumann.py -q
```
