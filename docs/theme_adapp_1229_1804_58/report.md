# Second-order AD gate for MRT and cumulant GEMM steps

## Scope

- Schema: `tensorlbm.ad.second_order_mrt_cumulant/v1`
- Cases: 54; passed: 54; failed: 0
- Precision: float64; seed: 20261229
- Finite-difference steps: gradient `1e-05`, scalar loss `1e-03`
- Loss: `sum(probe * f_final) / number_of_populations` with a fixed seeded probe.
- The gate covers double backward through MRT and cumulant collision, periodic streaming, hard/soft solids, and boundary closures on small synthetic D3Q19 states.

## Method

For each parameter direction `v`, the gate computes `Hv` by double backward and compares it with
`(grad(theta + h v) - grad(theta - h v)) / (2h)`.  It also compares `v.Hv` with a
Richardson-extrapolated central difference of the scalar loss.  GEMM-step gradients and HVPs
are finally compared with the eager chain.  The predeclared limits are:

| metric | limit |
|---|---:|
| `hvp_fd_rel_l2` | 1e-06 |
| `hvp_chain_rel_l2` | 1e-09 |
| `grad_chain_rel_l2` | 1e-09 |
| `scalar_second_rel` | 1e-04 |

## Results

| scenario | collision | kind | HVP vs FD | HVP chain | grad chain | scalar D2 | pass |
|---|---|---|---:|---:|---:|---:|:---:|
| periodic_1 | mrt | tau | 1.471e-10 | 0.000e+00 | 0.000e+00 | 3.815e-08 | yes |
| periodic_1 | mrt | rate1 | 3.531e-11 | 0.000e+00 | 0.000e+00 | 7.030e-07 | yes |
| periodic_1 | mrt | rate2 | 5.537e-11 | 0.000e+00 | 0.000e+00 | 8.633e-07 | yes |
| periodic_1 | mrt | state | 7.228e-11 | 0.000e+00 | 0.000e+00 | 1.937e-06 | yes |
| periodic_1 | cumulant | tau | 1.479e-10 | 0.000e+00 | 0.000e+00 | 4.408e-08 | yes |
| periodic_1 | cumulant | rate1 | 3.109e-11 | 0.000e+00 | 0.000e+00 | 9.097e-07 | yes |
| periodic_1 | cumulant | rate2 | 2.017e-11 | 0.000e+00 | 0.000e+00 | 3.698e-07 | yes |
| periodic_1 | cumulant | state | 1.190e-10 | 0.000e+00 | 0.000e+00 | 1.119e-07 | yes |
| periodic_3 | mrt | tau | 6.122e-10 | 0.000e+00 | 0.000e+00 | 2.961e-08 | yes |
| periodic_3 | mrt | rate1 | 5.958e-11 | 0.000e+00 | 0.000e+00 | 6.671e-09 | yes |
| periodic_3 | mrt | rate2 | 4.769e-11 | 0.000e+00 | 0.000e+00 | 1.849e-09 | yes |
| periodic_3 | mrt | state | 2.007e-10 | 0.000e+00 | 0.000e+00 | 4.666e-07 | yes |
| periodic_3 | cumulant | tau | 4.705e-10 | 0.000e+00 | 0.000e+00 | 1.774e-07 | yes |
| periodic_3 | cumulant | rate1 | 7.119e-11 | 0.000e+00 | 0.000e+00 | 5.733e-09 | yes |
| periodic_3 | cumulant | rate2 | 6.757e-11 | 0.000e+00 | 0.000e+00 | 1.295e-08 | yes |
| periodic_3 | cumulant | state | 1.904e-10 | 0.000e+00 | 0.000e+00 | 2.427e-08 | yes |
| hard_mask_2 | mrt | tau | 3.370e-10 | 0.000e+00 | 0.000e+00 | 1.635e-09 | yes |
| hard_mask_2 | mrt | rate1 | 3.642e-11 | 0.000e+00 | 0.000e+00 | 7.212e-09 | yes |
| hard_mask_2 | mrt | rate2 | 4.086e-11 | 0.000e+00 | 0.000e+00 | 5.621e-10 | yes |
| hard_mask_2 | mrt | state | 1.452e-10 | 2.022e-17 | 0.000e+00 | 1.038e-07 | yes |
| hard_mask_2 | cumulant | tau | 3.010e-10 | 3.529e-17 | 5.264e-17 | 8.447e-08 | yes |
| hard_mask_2 | cumulant | rate1 | 4.064e-11 | 3.138e-17 | 5.264e-17 | 1.392e-06 | yes |
| hard_mask_2 | cumulant | rate2 | 1.697e-11 | 4.330e-17 | 5.264e-17 | 2.565e-07 | yes |
| hard_mask_2 | cumulant | state | 1.609e-10 | 1.271e-16 | 5.264e-17 | 1.832e-06 | yes |
| soft_geometry_2 | mrt | tau | 3.391e-10 | 8.078e-17 | 9.830e-17 | 9.020e-08 | yes |
| soft_geometry_2 | mrt | rate1 | 3.814e-11 | 7.550e-17 | 9.830e-17 | 4.879e-10 | yes |
| soft_geometry_2 | mrt | rate2 | 4.099e-11 | 5.932e-17 | 9.830e-17 | 2.048e-08 | yes |
| soft_geometry_2 | mrt | state | 1.673e-10 | 1.136e-16 | 9.830e-17 | 4.714e-07 | yes |
| soft_geometry_2 | mrt | geometry | 9.610e-11 | 2.678e-16 | 9.830e-17 | 2.463e-08 | yes |
| soft_geometry_2 | cumulant | tau | 3.058e-10 | 1.185e-16 | 1.134e-16 | 2.694e-08 | yes |
| soft_geometry_2 | cumulant | rate1 | 4.001e-11 | 1.239e-16 | 1.134e-16 | 1.054e-08 | yes |
| soft_geometry_2 | cumulant | rate2 | 1.765e-11 | 1.032e-16 | 1.134e-16 | 2.929e-08 | yes |
| soft_geometry_2 | cumulant | state | 1.661e-10 | 1.453e-16 | 1.134e-16 | 1.501e-06 | yes |
| soft_geometry_2 | cumulant | geometry | 9.223e-11 | 2.569e-16 | 1.134e-16 | 2.111e-09 | yes |
| closures_2 | mrt | tau | 3.124e-10 | 0.000e+00 | 0.000e+00 | 5.487e-08 | yes |
| closures_2 | mrt | rate1 | 3.119e-11 | 0.000e+00 | 0.000e+00 | 4.614e-09 | yes |
| closures_2 | mrt | rate2 | 4.074e-11 | 0.000e+00 | 0.000e+00 | 5.252e-08 | yes |
| closures_2 | mrt | state | 1.589e-10 | 0.000e+00 | 0.000e+00 | 6.712e-07 | yes |
| closures_2 | mrt | inlet | 1.138e-11 | 0.000e+00 | 0.000e+00 | 1.068e-09 | yes |
| closures_2 | cumulant | tau | 2.839e-10 | 0.000e+00 | 0.000e+00 | 6.568e-08 | yes |
| closures_2 | cumulant | rate1 | 3.693e-11 | 0.000e+00 | 0.000e+00 | 5.097e-09 | yes |
| closures_2 | cumulant | rate2 | 1.678e-11 | 0.000e+00 | 0.000e+00 | 8.411e-07 | yes |
| closures_2 | cumulant | state | 1.773e-10 | 0.000e+00 | 0.000e+00 | 1.235e-07 | yes |
| closures_2 | cumulant | inlet | 1.228e-11 | 0.000e+00 | 0.000e+00 | 1.180e-09 | yes |
| free_weight_2 | mrt | tau | 1.753e-10 | 1.398e-16 | 1.694e-16 | 1.649e-08 | yes |
| free_weight_2 | mrt | rate1 | 3.851e-11 | 1.595e-16 | 1.694e-16 | 8.870e-09 | yes |
| free_weight_2 | mrt | rate2 | 5.445e-11 | 1.621e-16 | 1.694e-16 | 9.854e-09 | yes |
| free_weight_2 | mrt | state | 1.676e-10 | 1.781e-16 | 1.694e-16 | 3.736e-08 | yes |
| free_weight_2 | mrt | weight | 1.143e-10 | 2.075e-16 | 1.694e-16 | 3.023e-08 | yes |
| free_weight_2 | cumulant | tau | 1.799e-10 | 2.047e-16 | 1.976e-16 | 6.786e-08 | yes |
| free_weight_2 | cumulant | rate1 | 3.823e-11 | 2.031e-16 | 1.976e-16 | 4.503e-08 | yes |
| free_weight_2 | cumulant | rate2 | 3.057e-11 | 2.471e-16 | 1.976e-16 | 1.545e-07 | yes |
| free_weight_2 | cumulant | state | 1.998e-10 | 2.223e-16 | 1.976e-16 | 9.346e-07 | yes |
| free_weight_2 | cumulant | weight | 1.165e-10 | 2.249e-16 | 1.976e-16 | 7.724e-08 | yes |

## Interpretation and limits

A pass establishes second-order numerical consistency for the declared synthetic cases only.
It does not validate a physical flow, grid convergence, or production-scale stability.
The cumulant `omega_odd` option is intentionally excluded because the D3Q19 kernel does not
use it; the tested cumulant rates are `omega_b` and `omega_even`.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1804_58_second_order_mrt_cumulant.py \
    --json docs/theme_adapp_1229_1804_58/results.json \
    --md docs/theme_adapp_1229_1804_58/report.md
PYTHONPATH=src python3 tools/theme_adapp_1229_1804_58_second_order_mrt_cumulant.py \
    --verify docs/theme_adapp_1229_1804_58/results.json
```

Review status: pending independent review.
