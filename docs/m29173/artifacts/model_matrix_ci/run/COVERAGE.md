# Model matrix CI coverage (machine-generated)

Model-as-matrix-key coverage report. One row per registry entry, one
column per analytic case. Cells are the status of that (model, case)
pair at every requested relaxation time.

Legend: `PASS` gate case passed · `**FAIL**` gate case outside tolerance ·
`guard` constructible-only model (LES: no molecular-ν reference) ·
`n/a` declared inapplicable · `MISSING` coverage hole.

- coverage: **100.0%** (61/61 declared cells executed)
- gate-model pass rate: 100.0%
- gate failures: none
- missing cells: none
- verdict: **PASS** (min coverage 85%)

## Matrix

| model | acoustic_decay | feq_fixed_point | shear_decay | tg_decay | wall_poiseuille |
|---|---|---|---|---|---|
| `d3q19/bgk` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q19/cascaded` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q19/cumulant` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q19/mrt` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q19/mrt-smag` (guard) | n/a | guard | n/a | n/a | guard |
| `d3q19/rlbm` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q19/trt` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q27/cascaded` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q27/cascaded-impl2` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q27/cascaded-les` (guard) | n/a | guard | n/a | n/a | guard |
| `d3q27/cumulant-geier` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q27/cumulant-legacy` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q27/kbc` (gate) | PASS | PASS | PASS | PASS | PASS |
| `d3q27/kbc-les` (guard) | n/a | guard | n/a | n/a | guard |

## Registry provenance

| model | lattice | implementation | tau arg | params | enforcement |
|---|---|---|---|---|---|
| `d3q19/bgk` | D3Q19 | `tensorlbm.solver3d:collide_bgk3d` | `tau` | `{}` | gate |
| `d3q19/cascaded` | D3Q19 | `tensorlbm.cascaded_collision:collide_cascaded_d3q19` | `tau` | `{"s_bulk": 1.0}` | gate |
| `d3q19/cumulant` | D3Q19 | `tensorlbm.cumulant:collide_cumulant_d3q19` | `tau` | `{"C_s": 0.0, "omega_b": 1.0}` | gate |
| `d3q19/mrt` | D3Q19 | `tensorlbm.solver3d:collide_mrt3d` | `tau` | `{"s_e": 1.19, "s_eps": 1.4, "s_q": 1.2}` | gate |
| `d3q19/mrt-smag` | D3Q19 | `tensorlbm.turbulence.turbulence:collide_smagorinsky_mrt3d` | `tau` | `{"C_s": 0.1}` | guard |
| `d3q19/rlbm` | D3Q19 | `tensorlbm.solver3d:collide_rlbm3d` | `tau` | `{}` | gate |
| `d3q19/trt` | D3Q19 | `tensorlbm.solver3d:collide_trt3d` | `tau_plus` | `{"lambda_trt": 0.1875}` | gate |
| `d3q27/cascaded` | D3Q27 | `tensorlbm.advanced_collision:collide_cascaded_d3q27` | `tau` | `{"C_s": 0.0, "s_bulk": 1.0}` | gate |
| `d3q27/cascaded-impl2` | D3Q27 | `tensorlbm.cascaded_collision:collide_cascaded_d3q27` | `tau` | `{"s_bulk": 1.0}` | gate |
| `d3q27/cascaded-les` | D3Q27 | `tensorlbm.advanced_collision:collide_cascaded_d3q27` | `tau` | `{"C_s": 0.1}` | guard |
| `d3q27/cumulant-geier` | D3Q27 | `tensorlbm.cumulant:collide_cumulant_geier_d3q27` | `tau` | `{"C_s": 0.0, "omega_b": 1.0}` | gate |
| `d3q27/cumulant-legacy` | D3Q27 | `tensorlbm.cumulant:collide_cumulant_d3q27` | `tau` | `{"C_s": 0.0, "omega_b": 1.0}` | gate |
| `d3q27/kbc` | D3Q27 | `tensorlbm.advanced_collision:collide_kbc_d3q27` | `tau` | `{"C_s": 0.0, "beta": 0.99}` | gate |
| `d3q27/kbc-les` | D3Q27 | `tensorlbm.advanced_collision:collide_kbc_d3q27` | `tau` | `{"C_s": 0.1, "beta": 0.99}` | guard |

## Case definitions (reference is a formula, not a stored table)

| case | reference | enforcement | tolerance | metrics |
|---|---|---|---|---|
| `acoustic_decay` | periodic acoustic wave: measured 4nu/3+nu_b vs analytic 4nu/3+(2/9)(1/s_b-1/2), amp=1e-4 | gate | 3% | S_meas, S_ref, acoustic_rel_error_pct, nu_b_implied, fit_r2 |
| `feq_fixed_point` | equilibrium fixed point + exact conservation of rho and u (algebraic identity) | gate | round-off | max relative \|C(f_eq)-f_eq\|, max \|rho'-rho\|, max \|u'-u\| |
| `shear_decay` | periodic shear wave decay: fitted nu vs analytic nu=(tau-1/2)/3, u0=0.01 | gate | 3% | nu_fit, nu_ref, nu_rel_error_pct, fit_r2, mass_drift_rel |
| `tg_decay` | Taylor-Green vortex at u0=0.1: fitted nu vs analytic, advisory (O(Ma^2) probe) | advisory | 5% | nu_fit, nu_ref, nu_rel_error_pct (advisory), energy_series_rel_l2_pct |
| `wall_poiseuille` | steady plane Poiseuille between two half-way bounce-back walls: velocity profile vs the analytic parabola (walls at Y=+-1/2), implied wall offset, channel symmetry | gate | 3% | rel_l2_pct, wall_offset_lattice, symmetry_rel, mass_drift_rel, u_center_rel_err_pct |

Taus swept: 0.60, 0.80

