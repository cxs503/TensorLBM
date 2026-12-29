# X01 - SUBOFF bare-hull geometry fidelity and C_T normalisation audit

Generated 2026-12-29T15:56:07.281020+00:00 by `tools/suboff_accuracy/x01_geometry_fidelity.py`.
Every number below is produced by that script; nothing is transcribed by hand.

## 1. Analytic reference quantities (in-repo DARPA profile)

| quantity | value |
|---|---:|
| reference hull length (lu) | 240 |
| r_over_l used by the solver | 0.0583430572 |
| area, panel Gauss-Legendre (lu^2) | 18188.05543 |
| area, conical-frustum sum (lu^2) | 18188.05346 |
| area, in-repo trapezoid + finite difference (lu^2) | 18188.05541 |
| area, in-repo `suboff_statistics` (lu^2) | 18187.93 |
| area / L^2 | 0.315764851 |
| rel diff Gauss vs in-repo trapezoid | 1.32e-09 |
| rel diff frustum vs in-repo trapezoid | -1.07e-07 |
| rel diff Gauss vs frustum | 1.08e-07 |
| self-convergence of the area (panel doubling) | 0 |
| volume, Gauss (lu^3) | 117072.5179 |
| volume, frustum (lu^3) | 117072.5053 |
| volume, in-repo `suboff_statistics` (lu^3) | 117072.45 |
| rel diff volume Gauss vs in-repo statistics | 5.8e-07 |
| int r|r'| dx / R^2 (closed-form identity, exact = 1) | 0.999999999967 |
| closed-form staircase face area ratio | 1.32635984 |

Physical hull (L = 4.356 m):

| quantity | value |
|---|---:|
| analytic wetted area (m^2) | 5.991554692 |
| in-repo trapezoid area (m^2) | 5.991554684 |
| frozen benchmark WSA (m^2) | 5.998 |
| analytic vs frozen WSA (%) | -0.1075 |
| analytic displacement (m^3) | 0.69997874 |
| Table 1 displacement (m^3) | 0.708 |
| analytic vs Table 1 displacement (%) | -1.133 |
| analytic prismatic coefficient | 0.791941 |
| Table 1 nominal Cb | 0.8 |
| analytic vs nominal Cb (%) | -1.007 |
| L/D from the solver configuration | 8.57 |
| L/D recorded in Table 1 | 8.57 |
| L/D from L = 4.356 m, D = 0.508 m | 8.574803 |

## 2. Radius convention

The solver builds the hull with `SuboffConfig.r_over_l`; the same module also carries the DARPA offset constants (`_SUBOFF_RMAX_FT`, `_SUBOFF_L_FT`).

| quantity | value |
|---|---:|
| r_over_l from the configuration | 0.0583430572 |
| r_over_l from the DARPA constants | 0.0583090342 |
| radius inflation (%) | 0.05835 |
| area inflation (%) | 0.05955 |
| volume inflation (%) | 0.1167 |
| induced C_T bias (%) | -0.05952 |

## 3. Voxel geometry per hull length (production mask, production placement)

| L (lu) | D (cells) | cells | V_vox/V_an | A_face/A_an | A_face closed form | A_proj/A_an | rough RMS (lu) | rough RMS/D | tail cells | tail area frac |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 3.501 | 227 | 0.992752 | 1.231578 | 1.326360 | 0.968629 | 0.1866 | 0.05331 | 1 | 0.00243 |
| 40 | 4.667 | 629 | 1.160511 | 1.421152 | 1.326360 | 1.099899 | 0.2589 | 0.05547 | 1 | 0.00243 |
| 60 | 7.001 | 1785 | 0.975805 | 1.328344 | 1.326360 | 1.015045 | 0.2049 | 0.02927 | 2 | 0.00243 |
| 90 | 10.502 | 6307 | 1.021584 | 1.372329 | 1.326360 | 1.046259 | 0.2311 | 0.02201 | 2 | 0.00243 |
| 120 | 14.002 | 14269 | 0.975054 | 1.370130 | 1.326360 | 1.051553 | 0.2447 | 0.01748 | 3 | 0.00243 |
| 180 | 21.004 | 49677 | 1.005812 | 1.329126 | 1.326360 | 1.002426 | 0.2128 | 0.01013 | 12 | 0.00243 |
| 240 | 28.005 | 116629 | 0.996212 | 1.349787 | 1.326360 | 1.026220 | 0.2424 | 0.00866 | 34 | 0.00243 |

`A_face` counts axis-aligned solid-fluid faces; `A_proj` is the normal-corrected estimator `sum 1/||n||_1` (the raw area behind `bfl_surface_area_weights`).

Axial representation:

| L (lu) | first solid x | last solid x | bow tip x | stern tip x | solid columns | tail columns solid / available |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 6 | 36 | 6.000 | 36.000 | 31 | 1 / 1 |
| 40 | 8 | 48 | 8.000 | 48.000 | 41 | 1 / 1 |
| 60 | 12 | 72 | 12.000 | 72.000 | 61 | 2 / 2 |
| 90 | 18 | 108 | 18.000 | 108.000 | 91 | 2 / 2 |
| 120 | 24 | 144 | 24.000 | 144.000 | 121 | 3 / 3 |
| 180 | 36 | 216 | 36.000 | 216.000 | 181 | 4 / 4 |
| 240 | 48 | 288 | 48.000 | 288.000 | 241 | 6 / 6 |

## 4. Axis-phase sensitivity

| L (lu) | offset (cells) | cells | V_vox/V_an | A_face/A_an | A_proj/A_an |
|---:|---:|---:|---:|---:|---:|
| 40 | 0.00 | 629 | 1.160511 | 1.421152 | 1.099899 |
| 40 | 0.25 | 538 | 0.992616 | 1.373649 | 1.046475 |
| 40 | 0.50 | 516 | 0.952025 | 1.155923 | 0.851799 |
| 40 | 0.75 | 538 | 0.992616 | 1.373649 | 1.046475 |
| 120 | 0.00 | 14269 | 0.975054 | 1.370130 | 1.051553 |
| 120 | 0.25 | 14642 | 1.000542 | 1.324826 | 0.997647 |
| 120 | 0.50 | 14780 | 1.009972 | 1.324826 | 0.994870 |
| 120 | 0.75 | 14642 | 1.000542 | 1.324826 | 0.997647 |
| 240 | 0.00 | 116629 | 0.996212 | 1.349787 | 1.026220 |
| 240 | 0.25 | 117348 | 1.002353 | 1.326365 | 0.999613 |
| 240 | 0.50 | 117152 | 1.000679 | 1.326145 | 0.998463 |
| 240 | 0.75 | 117348 | 1.002353 | 1.326365 | 0.999613 |

## 5. Frozen-anchor recomputation (in-repo Table 14 transcription)

Anchor: 5.92 kn, 87.4 N, U = 3.0455085 m/s, Re_L = 1.164727e+07 (frozen 1.1647e+07, diff 0.00228 %).

| area convention | area (m^2) | C_T_exp | rel to frozen 0.003142 (%) |
|---|---:|---:|---:|
| frozen_wsa_5.998_m2 | 5.998 | 0.0031420663 | 0.002109 |
| analytic_profile_m2 | 5.9915547 | 0.0031454463 | 0.1097 |
| pi_D_L_darpa_m2 | 6.951867 | 0.0027109427 | -13.72 |
| pi_D_L_solver_radius_m2 | 6.9557633 | 0.0027094242 | -13.77 |
| voxel_face_area_L40_m2 | 8.5149128 | 0.0022133067 | -29.56 |
| voxel_proj_area_L40_m2 | 6.5901064 | 0.0028597586 | -8.983 |

Area implied by the frozen C_T_exp = 5.9981265 m^2 (0.002109 % vs the declared 5.998 m^2).

Table 14 bare-hull ladder under both area conventions:

| speed (kn) | R (N) | Re_L | C_T (frozen WSA) | C_T (analytic WSA) |
|---:|---:|---:|---:|---:|
| 5.92 | 87.4 | 1.164727e+07 | 0.0031420663 | 0.0031454463 |
| 10.0 | 242.2 | 1.967443e+07 | 0.0030515568 | 0.0030548395 |
| 11.84 | 332.9 | 2.329453e+07 | 0.0029919733 | 0.0029951919 |
| 13.92 | 451.5 | 2.738681e+07 | 0.0029358009 | 0.0029389591 |
| 16.0 | 576.9 | 3.147909e+07 | 0.0028392779 | 0.0028423322 |
| 17.99 | 697.0 | 3.539431e+07 | 0.0027134247 | 0.0027163436 |

## 6. Preregistered blind predictions

| id | statement | measured | threshold | confirmed |
|---|---|---:|---|---:|
| P1 | independent quadratures reproduce the in-repo trapezoid area | 1.31945e-09 | |rel diff| <= 1e-5 | yes |
| P1b | in-repo suboff_statistics (2000-point) area agrees with the independent area | -6.89656e-06 | |rel diff| <= 1e-4 | yes |
| P2 | staircase face-count area ratio converges to the closed form at L=240 | 0.0176627 | |rel diff| <= 0.01 | NO |
| P2b | parallel-midbody lateral face count per column matches the exact digital-disk count | 0 | == 0 | yes |
| P2c | the continuum closed form 8R is within 1% of the digital count at L=240 | 0.0355417 | |rel diff| <= 0.01 | NO |
| P3a | normal-corrected area within 1% for L>=120 | 0.0515532 | |ratio-1| <= 0.01 | NO |
| P3b | normal-corrected area off by >2% for L<=40 | 0.0998992 | |ratio-1| > 0.02 | yes |
| P4a | displacement within 2% for L>=120 | 0.0249462 | |ratio-1| <= 0.02 | NO |
| P4b | displacement off by >=5% for L<=40 | 0.160511 | |ratio-1| >= 0.05 | yes |
| P5 | stern tail segment carries no solid cell at L<=60 | 2 | == 0 | NO |
| P6a | anchor recomputed with the frozen WSA reproduces 0.003142 | 2.10918e-05 | |rel diff| <= 1e-4 | yes |
| P6b | anchor recomputed with the analytic area is higher by 0.09-0.13% | 0.109685 | 0.09 <= pct <= 0.13 | yes |
| P7 | half-cell axis shift changes the displacement by >2% at L=40 | 0.17965 | > 0.02 | yes |

## 7. Scope and limits

- No solver step is executed; the audit covers the deterministic geometry and normalisation terms only. The conversion of the staircase roughness amplitude into a friction penalty needs a hydrodynamics model and belongs to the staircase-versus-smooth force ladder.
- The profile itself is taken as the reference: the audit verifies the quadrature and the voxelisation of the in-repo definition, not the transcription of the DARPA offset tables.
- Only the bare hull (AFF-1) is audited; sail and stern appendages are out of scope.

