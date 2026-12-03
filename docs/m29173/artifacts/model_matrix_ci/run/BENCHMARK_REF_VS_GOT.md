# Model matrix: reference vs got (machine-generated)

Each row is a gate cell: the reference comes from the closed-form
solution of the case (never a stored result), the got value is measured
from the run recorded in `model_matrix.json`. Error = signed relative
deviation of the fitted quantity from its analytic value.

| model | case | tau | quantity | ref | got | error % | verdict |
|---|---|---|---|---|---|---|---|
| `d3q19/bgk` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.06667 | 0.06670 | +0.04 | OK |
| `d3q19/bgk` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 6.245e-17 | - | OK |
| `d3q19/bgk` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03387 | +1.61 | OK |
| `d3q19/bgk` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/bgk` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.20000 | 0.20093 | +0.46 | OK |
| `d3q19/bgk` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.816e-17 | - | OK |
| `d3q19/bgk` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10106 | +1.06 | OK |
| `d3q19/bgk` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/cascaded` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.15556 | 0.15437 | -0.77 | OK |
| `d3q19/cascaded` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.793e-17 | - | OK |
| `d3q19/cascaded` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.19 | OK |
| `d3q19/cascaded` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/cascaded` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.24444 | 0.24638 | +0.79 | OK |
| `d3q19/cascaded` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.793e-17 | - | OK |
| `d3q19/cascaded` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10043 | +0.43 | OK |
| `d3q19/cascaded` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/cumulant` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.15556 | 0.15528 | -0.18 | OK |
| `d3q19/cumulant` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.816e-17 | - | OK |
| `d3q19/cumulant` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.19 | OK |
| `d3q19/cumulant` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/cumulant` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.24444 | 0.24661 | +0.88 | OK |
| `d3q19/cumulant` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.816e-17 | - | OK |
| `d3q19/cumulant` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10043 | +0.43 | OK |
| `d3q19/cumulant` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/mrt` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.12007 | 0.12009 | +0.01 | OK |
| `d3q19/mrt` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 6.069e-16 | - | OK |
| `d3q19/mrt` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.19 | OK |
| `d3q19/mrt` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/mrt` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.20896 | 0.21042 | +0.70 | OK |
| `d3q19/mrt` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 6.069e-16 | - | OK |
| `d3q19/mrt` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10043 | +0.43 | OK |
| `d3q19/mrt` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/mrt-smag` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 6.069e-16 | - | OK |
| `d3q19/mrt-smag` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | GUARD |
| `d3q19/mrt-smag` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 6.069e-16 | - | OK |
| `d3q19/mrt-smag` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | GUARD |
| `d3q19/rlbm` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.06667 | 0.06670 | +0.04 | OK |
| `d3q19/rlbm` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.816e-17 | - | OK |
| `d3q19/rlbm` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.19 | OK |
| `d3q19/rlbm` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/rlbm` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.20000 | 0.20093 | +0.46 | OK |
| `d3q19/rlbm` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.816e-17 | - | OK |
| `d3q19/rlbm` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10043 | +0.43 | OK |
| `d3q19/rlbm` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/trt` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.06667 | 0.06670 | +0.04 | OK |
| `d3q19/trt` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.429e-17 | - | OK |
| `d3q19/trt` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03324 | -0.28 | OK |
| `d3q19/trt` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q19/trt` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.20000 | 0.20093 | +0.46 | OK |
| `d3q19/trt` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.816e-17 | - | OK |
| `d3q19/trt` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10004 | +0.04 | OK |
| `d3q19/trt` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/cascaded` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.15556 | 0.15497 | -0.37 | OK |
| `d3q27/cascaded` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.220e-16 | - | OK |
| `d3q27/cascaded` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.19 | OK |
| `d3q27/cascaded` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/cascaded` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.24444 | 0.24653 | +0.85 | OK |
| `d3q27/cascaded` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.220e-16 | - | OK |
| `d3q27/cascaded` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10043 | +0.43 | OK |
| `d3q27/cascaded` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/cascaded-impl2` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.15556 | 0.15437 | -0.77 | OK |
| `d3q27/cascaded-impl2` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.414e-16 | - | OK |
| `d3q27/cascaded-impl2` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.19 | OK |
| `d3q27/cascaded-impl2` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/cascaded-impl2` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.24444 | 0.24638 | +0.79 | OK |
| `d3q27/cascaded-impl2` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.414e-16 | - | OK |
| `d3q27/cascaded-impl2` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10043 | +0.43 | OK |
| `d3q27/cascaded-impl2` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/cascaded-les` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.220e-16 | - | OK |
| `d3q27/cascaded-les` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | GUARD |
| `d3q27/cascaded-les` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.220e-16 | - | OK |
| `d3q27/cascaded-les` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | GUARD |
| `d3q27/cumulant-geier` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.15556 | 0.15497 | -0.37 | OK |
| `d3q27/cumulant-geier` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 1.024e-15 | - | OK |
| `d3q27/cumulant-geier` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.19 | OK |
| `d3q27/cumulant-geier` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/cumulant-geier` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.24444 | 0.24653 | +0.85 | OK |
| `d3q27/cumulant-geier` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 1.024e-15 | - | OK |
| `d3q27/cumulant-geier` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10043 | +0.43 | OK |
| `d3q27/cumulant-geier` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/cumulant-legacy` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.15556 | 0.15437 | -0.77 | OK |
| `d3q27/cumulant-legacy` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.414e-16 | - | OK |
| `d3q27/cumulant-legacy` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.19 | OK |
| `d3q27/cumulant-legacy` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/cumulant-legacy` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.24444 | 0.24638 | +0.79 | OK |
| `d3q27/cumulant-legacy` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 3.414e-16 | - | OK |
| `d3q27/cumulant-legacy` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10043 | +0.43 | OK |
| `d3q27/cumulant-legacy` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/kbc` | acoustic_decay | 0.6 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.06667 | 0.06670 | +0.04 | OK |
| `d3q27/kbc` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.220e-16 | - | OK |
| `d3q27/kbc` | shear_decay | 0.6 | shear viscosity nu | 0.03333 | 0.03373 | +1.20 | OK |
| `d3q27/kbc` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/kbc` | acoustic_decay | 0.8 | 4 nu/3 + nu_b (sound attenuation, bulk channel) | 0.20000 | 0.20093 | +0.46 | OK |
| `d3q27/kbc` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.220e-16 | - | OK |
| `d3q27/kbc` | shear_decay | 0.8 | shear viscosity nu | 0.10000 | 0.10044 | +0.44 | OK |
| `d3q27/kbc` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | OK |
| `d3q27/kbc-les` | feq_fixed_point | 0.6 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.220e-16 | - | OK |
| `d3q27/kbc-les` | wall_poiseuille | 0.6 | shear viscosity nu | nan | nan | - | GUARD |
| `d3q27/kbc-les` | feq_fixed_point | 0.8 | max rel. deviation from the f_eq fixed point (and rho,u conservation) | 0 (exact) | 2.220e-16 | - | OK |
| `d3q27/kbc-les` | wall_poiseuille | 0.8 | shear viscosity nu | nan | nan | - | GUARD |

## Advisory cells (finite-Mach probe; recorded, not gated)

| model | tau | u0 | Ma | nu_rel_error_pct | energy_series_rel_l2_pct |
|---|---|---|---|---|---|
| `d3q19/bgk` | 0.6 | 0.100 | 0.173 | +1.18 | +4.78 |
| `d3q19/bgk` | 0.8 | 0.100 | 0.173 | +1.69 | +3.41 |
| `d3q19/cascaded` | 0.6 | 0.100 | 0.173 | +1.10 | +4.63 |
| `d3q19/cascaded` | 0.8 | 0.100 | 0.173 | +1.41 | +3.25 |
| `d3q19/cumulant` | 0.6 | 0.100 | 0.173 | +1.14 | +4.65 |
| `d3q19/cumulant` | 0.8 | 0.100 | 0.173 | +1.42 | +3.25 |
| `d3q19/mrt` | 0.6 | 0.100 | 0.173 | +1.16 | +4.64 |
| `d3q19/mrt` | 0.8 | 0.100 | 0.173 | +1.40 | +3.25 |
| `d3q19/rlbm` | 0.6 | 0.100 | 0.173 | +1.15 | +4.61 |
| `d3q19/rlbm` | 0.8 | 0.100 | 0.173 | +1.40 | +3.25 |
| `d3q19/trt` | 0.6 | 0.100 | 0.173 | +0.61 | +4.34 |
| `d3q19/trt` | 0.8 | 0.100 | 0.173 | +1.21 | +3.15 |
| `d3q27/cascaded` | 0.6 | 0.100 | 0.173 | +1.14 | +4.65 |
| `d3q27/cascaded` | 0.8 | 0.100 | 0.173 | +1.42 | +3.25 |
| `d3q27/cascaded-impl2` | 0.6 | 0.100 | 0.173 | +1.10 | +4.63 |
| `d3q27/cascaded-impl2` | 0.8 | 0.100 | 0.173 | +1.41 | +3.25 |
| `d3q27/cumulant-geier` | 0.6 | 0.100 | 0.173 | +1.10 | +4.63 |
| `d3q27/cumulant-geier` | 0.8 | 0.100 | 0.173 | +1.41 | +3.25 |
| `d3q27/cumulant-legacy` | 0.6 | 0.100 | 0.173 | +1.10 | +4.63 |
| `d3q27/cumulant-legacy` | 0.8 | 0.100 | 0.173 | +1.41 | +3.25 |
| `d3q27/kbc` | 0.6 | 0.100 | 0.173 | +1.15 | +4.61 |
| `d3q27/kbc` | 0.8 | 0.100 | 0.173 | +1.40 | +3.25 |
