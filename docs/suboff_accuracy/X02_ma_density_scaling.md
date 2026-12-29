# X02 - Mach-ladder thermodynamic consistency of the SUBOFF bare-hull fast path

Generated 2026-12-29T18:00:48.828430+00:00 by `tools/suboff_accuracy/x02_ma_density_scaling.py` (numbers injected, no hand copy).

Verdict (registered criteria): **FAIL**; verdict (amended criteria): **FAIL**.

## Chain and quantity

- chain: differentiable_step(soft=fixed production weight) + obstacle_force (eager form of tensorlbm.suboff_fast_cpu)
- quantity: time-averaged ln(rho) versus (u_in^2-|u|^2)/(2 c_s^2) upstream of the bow, outside the soft band
- stagnation density rise of the isothermal lattice: Ma^2/2 (isothermal LBM: delta rho/rho0 = u_in^2/(2 c_s^2))
- window: 84*L/c_s steps (7 longitudinal and 20 transverse acoustic round trips)
- primary region: production weight `w >= 0.999`, `x_lo <= x <= x_nose - 0.4 L`
- Reynolds number held at 1000 (viscosity follows Ma).
- no C_T is reported; the drag history is a diagnostic only and is not stationary.

## Runs

| L | Ma | tau | grid | steps | s/step | direct slope d=0.15 | d=0.25 | d=0.40 | d=0.60 | wide (w>=0.99) | std X (d=0.40) | std Y (d=0.40) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.025 | 0.50069 | 34x34x96 | 4656 | 0.0930 | 1.0117 | 1.0322 | 1.0939 | 1.1346 | 0.9257 | 8.510e-06 | 9.712e-06 |
| 16 | 0.050 | 0.50139 | 34x34x96 | 4656 | 0.0923 | 1.0304 | 1.0462 | 1.1094 | 1.1830 | 0.9723 | 2.701e-05 | 3.113e-05 |
| 16 | 0.075 | 0.50208 | 34x34x96 | 4656 | 0.0931 | 1.0345 | 1.0498 | 1.1097 | 1.1848 | 0.9906 | 5.302e-05 | 6.124e-05 |
| 16 | 0.100 | 0.50277 | 34x34x96 | 4656 | 0.0903 | 1.0350 | 1.0499 | 1.1043 | 1.1711 | 0.9997 | 8.556e-05 | 9.874e-05 |
| 24 | 0.100 | 0.50416 | 50x50x144 | 6984 | 0.1474 | 1.0340 | 1.0563 | 1.1072 | 1.2301 | 1.0340 | 4.570e-05 | 5.139e-05 |

## Radial shells of the primary region

| L | Ma | slope inner shell | slope outer shell | slope between shells | offset variation (Y-X, inner minus outer) |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.025 | 1.0326 | 0.9585 | 1.2604 | 3.287e-06 |
| 16 | 0.050 | 1.0290 | 1.0203 | 1.2748 | 1.101e-05 |
| 16 | 0.075 | 1.0292 | 1.0335 | 1.2638 | 2.091e-05 |
| 16 | 0.100 | 1.0294 | 1.0268 | 1.2484 | 3.200e-05 |
| 24 | 0.100 | 1.0235 | 1.1003 | 1.2288 | 1.532e-05 |

## Mach separation (linear acoustic residual removed cell by cell)

`c2` is the spatial standard deviation of the cell-wise quadratic coefficient of `ln rho`; the
prediction is the same statistic of the Bernoulli regressor, so their ratio is the robust slope.

| L | region | robust slope | r | linear fraction at Ma_max | fit rel residual | exponent (std) | exponent (raw RMS) | c2 (std beta) | Bernoulli c2 (std xi) | c2 rel err |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.15 | 0.9990 | 0.9261 | 1.343 | 0.092 | 1.7147 | 1.0108 | - | - | - |
| 16 | 0.25 | 1.0084 | 0.9246 | 1.381 | 0.094 | 1.7031 | 1.0119 | - | - | - |
| 16 | 0.4 | 0.9633 | 0.8144 | 1.778 | 0.120 | 1.6734 | 0.9699 | 0.0080 | 0.0068 | 0.183 |
| 16 | 0.6 | 0.8309 | 0.6311 | 1.973 | 0.133 | 1.6728 | 0.9567 | - | - | - |
| 16 | wide | 1.0098 | 0.9449 | 1.200 | 0.082 | 1.7520 | 1.0341 | - | - | - |

Grid independence (primary region, common Ma 0.100): direct mean slope L=16 1.1043, L=24 1.1072, relative difference 0.0027.

Ladders without a Mach separation (fewer than three Mach numbers): 24.

## Checks

Registered criteria:
- direct_slope_in_band: FAIL
- naive_exponent_in_band: FAIL
- direct_grid_rel_diff_ok: PASS
- all_finite: PASS

Amended criteria (acoustic-residual-robust):
- robust_slope_in_band: FAIL
- c2_matches_bernoulli: FAIL
- robust_grid_rel_diff_ok: FAIL
- all_finite: PASS

Node class: unclassified (MemTotal 1012.8 GB).
