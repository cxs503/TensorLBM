# X73 — root cause of the nested SUBOFF AMR startup failure

Lane X73 reproduces, at container scale, the startup failure that the H1 lane recorded on the accelerator for every hull length it tried, and isolates its mechanism to the wall kernel. No resistance coefficient is produced or claimed here.

## 1. Result

* The nested frontend fails at root step 4 at hull length 20 (four populations, 4 root steps completed) with the population-health floor, and the failure is unchanged in float64 storage (root step 4).
* The same failure is reproduced by the wall kernel alone on a single uniform grid at the finest-level parameters (hull length 160, Re = 33333): it fails at step 29 with no AMR interface, no ghost layer and no reflux code.
* The instability is driven by the feedback of the local pre-stream velocity into the moving-wall velocity of the `wall_model_slip` closure. Freezing that velocity at its initial value, or using the plain stationary BFL mode, removes it: both survive (30 and 30 steps, peak speed 0.08464 and 0.07583 against the inflow 0.06).
* The smooth startup ramp of the frontend (activation 0, the co-moving transparent wall) is the worst configuration, not a cure: it fails at step 15 of the kernel probe and at root step 2 of the nested frontend, against 29 and 4 without it.

## 2. Mechanism

On a uniform field the first wall call replaces the population that would have been streamed out of a solid cell by the BFL reconstruction. With the convention of `bouzidi_bounce_back_d3q19` (`f_bc[d]` lands in `f[opp_d]`) the density change of one link is

```
q < 1/2 :  d_rho = 6 * rho * (c_d . u) * w_d
q >= 1/2:  d_rho = 3 * rho * (c_d . u) * w_d / q
moving wall (u_w):  d_rho -= 6 * rho * (c_d . u_w) * w_d
```

so a boundary node whose crossing links all point downstream gains exactly the inflow speed in one call. The probe measures this source and compares it with the closed form; the ratio is 0.99999969 for the production mode and 0.9999996 for the ramp, i.e. the formula holds to rounding. The moving-wall correction only cancels the source of the `q < 1/2` branch: for `q > 1/2` it leaves `3 * rho * (c_d . u) * w_d * (1/q - 2)` per link, which is why the transparent ramp still injects 0.01441 (against the inflow 0.06) and why it is not transparent.

The source is proportional to the local velocity, and in `wall_model_slip` mode the wall velocity is rebuilt from the local pre-stream velocity every step. A boundary-node disturbance therefore increases its own source, which is a positive feedback. The single-factor controls separate the ingredients: with the wall velocity frozen the peak speed grows 1.00246 per step instead of 1.03822; with every link at `q = 1/2` (plain bounce-back) it grows 1.00613; ten times the viscosity still fails at step 28; disabling the positivity limiter shows the raw populations going negative (-0.0001869).

The first wall call on the finest level of the failing nested run turns the density range [1, 1] into [0.96, 1.06] at grid [32, 32, 190], with the peak speed at [8, 8, 38]; the collision, streaming and interface stages that precede it leave the field uniform. The stage log is in `X73_stage_probe.json`.

## 3. Configuration fidelity against the H1 probes

The H1 ledger records the failing hull-length-20 probe with 219968 allocated cells, 3 refinement levels and Re = 33333.3 over 500 steps. The three-population configuration of this lane plans exactly 219968 cells with finest hull length 80, i.e. the same plan; the four-population base configuration of the bisect plans 414528 cells with finest hull length 160 and is a deeper configuration of the same family.

| run | root steps | status | failure root step | finest peak speed | finest density range | finest min population |
|---|---|---|---|---|---|---|
| three_populations_ramp0_60 | 60 | completed | n/a | 0.15438 | [0.90846, 1.1089] | 0.012284 |
| three_populations_ramp3000_60 | 5 | FloatingPointError | 5 | 0.45265 | [0.90828, 1.3644] | 1e-09 |

With a 3000-step startup ramp (the default of the H1 wrapper; the H1 ledger does not record the ramp setting) the cell-count-matched configuration fails at root step 5; without it the same configuration survives 60 root steps while its finest-level minimum population keeps falling, which is consistent with a failure inside the 500 steps that the H1 probe was given.

## 4. Nested frontend bisect (hull length 20, four populations)

| case | wall mode | status | failure root step | root steps | finest peak speed | finest min population |
|---|---|---|---|---|---|---|
| base | frontend | FloatingPointError | 4 | 4 | 0.24222 | 1e-09 |
| float64_storage | frontend | FloatingPointError | 4 | 4 | 0.24222 | 1e-09 |
| wall_ramp_3000 | frontend | FloatingPointError | 2 | 2 | 0.45201 | 1e-09 |
| lattice_speed_0p03 | frontend | completed | n/a | 6 | 0.13154 | 0.011665 |
| reynolds_3000 | frontend | FloatingPointError | 4 | 4 | 0.26139 | 1e-09 |
| no_deep_level | frontend | completed | n/a | 6 | 0.10407 | 0.016786 |
| deep_block_wide | frontend | FloatingPointError | 4 | 4 | 0.2423 | 1e-09 |
| wall_stress_on | frontend | FloatingPointError | 4 | 4 | 0.24123 | 1e-09 |
| natural_kbc | frontend | FloatingPointError | 4 | 4 | 0.22494 | 1e-09 |
| ghost_injection | frontend | FloatingPointError | 4 | 4 | 0.24247 | 1e-09 |
| smagorinsky_cs_0p05 | frontend | FloatingPointError | 4 | 4 | 0.2451 | 1e-09 |
| stationary_wall_mode | stationary | completed | n/a | 10 | 0.071774 | 0.020813 |
| stationary_wall_mode_stress_on | stationary | completed | n/a | 10 | 0.071696 | 0.020829 |

Every single-factor change of the frontend keeps the failure at root step 4, except the startup ramp (root step 2, worse), the halved lattice speed (delayed), the removal of the deepest level (delayed) and the stationary wall mode (removed). The stationary mode survives 10 root steps, and 10 root steps with the wall-stress model enabled.

## 5. Wall-kernel sweep at the finest-level parameters

| case | status | failure step | peak-speed growth per step | final peak speed | final min population | first-call source measured / predicted |
|---|---|---|---|---|---|---|
| base_slip_activation1 | population_floor | 29 | 1.03822 | 0.2253 | 1e-09 | 0.99999969 |
| slip_activation0 | speed_gate | 15 | 1.11646 | 0.3685 | 1e-09 | 0.9999996 |
| stationary_mode | completed | n/a | 1.00811 | 0.07583 | 0.02025 | 0.99999979 |
| frozen_wall_velocity | completed | n/a | 1.00246 | 0.08464 | 0.01678 | 0.99999978 |
| pure_bounce_back_q_half | completed | n/a | 1.00613 | 0.07201 | 0.02058 | 0.99999978 |
| q_clamped_0p25_0p75 | completed | n/a | 1.00337 | 0.08086 | 0.01921 | 0.99999978 |
| u_0p03 | completed | n/a | 1.00489 | 0.07397 | 0.01958 | 0.99999978 |
| nu_10x | population_floor | 28 | 1.04031 | 0.2291 | 1e-09 | 0.99999969 |
| wall_stress_on | population_floor | 30 | 1.03733 | 0.2281 | 1e-09 | 0.99999963 |
| natural_kbc | completed | n/a | 1.03581 | 0.2187 | 0.0007008 | 0.99999966 |
| float64 | population_floor | 29 | 1.03822 | 0.2253 | 1e-09 | 1 |
| no_positivity_limiter | population_floor | 29 | 1.03822 | 0.2253 | -0.0001869 | 0.99999969 |
| cumulant_smagorinsky_cs0p05 | population_floor | 29 | 1.03849 | 0.2269 | 1e-09 | 0.99999969 |

## 6. Wall-kernel sweep at hull length 80

| case | status | failure step | peak-speed growth per step | final peak speed | final min population | first-call source measured / predicted |
|---|---|---|---|---|---|---|
| base_slip_activation1 | completed | n/a | 1.01542 | 0.1099 | 0.01644 | 0.99999962 |
| slip_activation0 | speed_gate | 18 | 1.09593 | 0.3444 | 0.002256 | 0.99999955 |
| stationary_mode | completed | n/a | 1.00705 | 0.07357 | 0.02019 | 0.99999979 |
| frozen_wall_velocity | completed | n/a | 1.00378 | 0.07863 | 0.01967 | 0.99999974 |
| pure_bounce_back_q_half | completed | n/a | 1.00528 | 0.06992 | 0.02048 | 0.99999974 |
| q_clamped_0p25_0p75 | completed | n/a | 1.00375 | 0.07673 | 0.0199 | 0.99999974 |

The comparison of the two geometries shows that the growth rate is resolution dependent: the production mode grows 1.03822 per step at finest hull length 160 and 1.01542 at finest hull length 80, so the deeper configuration fails within 30 steps while the cell-count-matched one needs hundreds, which is what the two nested runs above show.

## 7. Longer single-level runs

| run | steps | status | final peak speed | final density range | final raw min population |
|---|---|---|---|---|---|
| nested_finest_stationary_150 | 150 | completed | 0.0857 | [0.97312, 1.0222] | 0.0195 |
| nested_finest_frozen_40 | 40 | completed | 0.08681 | [0.91793, 1.0611] | 0.01643 |

## 8. Submitted runs at the target scale

A submitted CPU run at hull length 60 with three populations and Re 1e5 in the frontend wall mode fails immediately: non-finite population detected at root_step=1, level=1, stage=post_collision; minimum_before=-2.5379449606634956e+27, minimum_after=nan, minimum_alpha=nan. The failure is therefore reproduced at the target scale as well, and it is faster than at hull length 20.

The stationary wall mode at the same hull length 60 configuration completes 2 root steps with a finest-level peak speed of 0.07356 and a minimum population of 0.01927, and at hull length 40 it completes 6 root steps with 0.07391 and 0.02023. Longer stationary runs (20 and 8 root steps at hull length 60, 60 and 30 root steps at hull length 20) aborted inside the process with a glibc heap-corruption message and produced no result, so the mitigation is confirmed only for short runs at the target scale.

## 9. What this does not establish

* No resistance coefficient and no stationarity three-piece: every run here stops within tens to hundreds of steps.
* The stationary mode is verified as a stable startup, not as an accurate wall model. Its effect on the main anchor is untested, and the wall-stress model was only exercised for 10 root steps.
* The frontend hard-codes `bfl_wall_mode="wall_model_slip"`; the mitigation was applied through a wrapper that overrides the argument, not through a change to the frontend, which this lane is not allowed to modify.
* A secondary observation is left open: in the stable stationary run the deepest coarse-fine interface reports a raw mass mismatch of up to 1.009 lattice mass units while the two outer interfaces stay at or below 0.01068. That may limit the deepest-level configuration and needs its own experiment.

## 10. Reproduction

```
python3 tools/suboff_accuracy/x73_nested_bisect.py --table --output docs/suboff_accuracy/X73_nested_bisect.json
python3 tools/suboff_accuracy/x73_nested_bisect.py --label three_populations --set '{"steps": 60, "deep-wall-margin": 0, "deep-wake-cells": 0}'
python3 tools/suboff_accuracy/x73_make_report.py
python3 tools/suboff_accuracy/x73_nested_bisect.py --label base --set '{"steps": 4}' --instrument --output docs/suboff_accuracy/X73_stage_probe.json
python3 tools/suboff_accuracy/x73_kernel_sweep.py --geometry nested_finest --steps 30 --output /tmp/x73_nested_finest.json
python3 tools/suboff_accuracy/x73_kernel_sweep.py --geometry l80 --steps 30 --output /tmp/x73_l80.json
python3 -m pytest tools/suboff_accuracy/x73_wall_kernel_probe_test.py -q
```

