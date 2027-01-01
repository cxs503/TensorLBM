# X325 -- Q6 defect-fix proposal for R07: reference-equilibrium shifted fp32 BGK collision

Generated from `docs/suboff_accuracy/X325_shifted_bgk_precision.json` (payload_sha256 `d10c9a65c1eeb215`); every number is injected from that file.

**Status: implementation + in-container operator evidence, pending independent review.**

- tau = 0.5 + 3 u_in L / Re; u_in = 0.06; m = [rho, Jx, Jy, Jz, Kxx, Kyy, Kzz, Kxy, Kxz, Kyz];  K_ij = J_i J_j / rho
- probe: one cell, pure shear-stress deviation h (max|h| = 0.250, stress_xy = 1.000); up to 600 collisions (adaptive window per config, X17 rule), 13 amplitudes x 12 configurations.

## 1. Operator probe: viscosity recovery error e (nu_eff / nu_intended - 1)

| config | tau-0.5 | steps | e_param % | direct max\|e\| % | direct >5% cells | direct stall cells | shifted max\|e\| % | shifted >5% cells | shifted stall cells | fp64 max\|e\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bench_res1e5_L40 | 7.200e-05 | 600 | -0.003 | 100.000 | 3 | 2 | 0.003 | 0 | 0 | 1.218e-10 |
| bench_res1e5_L120 | 2.160e-04 | 600 | -0.002 | 100.000 | 2 | 1 | 0.002 | 0 | 0 | 6.461e-10 |
| bench_res1e5_L240 | 4.320e-04 | 463 | -0.000 | 100.000 | 2 | 1 | 0.000 | 0 | 0 | 2.560e-10 |
| res2e6_L40 | 3.600e-06 | 600 | 0.170 | 100.000 | 5 | 5 | 0.190 | 0 | 0 | 2.060e-08 |
| anchor_L40 | 6.182e-07 | 600 | -1.171 | 100.000 | 9 | 7 | 3.374 | 0 | 0 | 5.100e-08 |
| anchor_L60 | 9.273e-07 | 600 | -0.367 | 100.000 | 9 | 7 | 1.799 | 0 | 0 | 2.275e-08 |
| anchor_L120 | 1.855e-06 | 600 | -0.367 | 164.535 | 6 | 5 | 0.893 | 0 | 0 | 1.832e-08 |
| anchor_L240 | 3.709e-06 | 600 | 0.035 | 100.000 | 5 | 4 | 0.099 | 0 | 0 | 1.619e-08 |
| h2re12e6_L60 | 9.000e-07 | 600 | -0.659 | 100.000 | 9 | 7 | 1.989 | 0 | 0 | 3.454e-09 |
| lowre_1e3_L60 | 1.080e-02 | 20 | 0.000 | 0.536 | 0 | 0 | 0.000 | 0 | 0 | 5.290e-11 |
| lowre_1e5_L60 | 1.080e-04 | 600 | -0.003 | 100.000 | 3 | 2 | 0.003 | 0 | 0 | 1.429e-10 |
| lowre_1e6_L60 | 1.080e-05 | 600 | 0.033 | 100.000 | 5 | 3 | 0.035 | 0 | 0 | 1.131e-09 |

### anchor_L60 per-amplitude table (tau-0.5 = 9.273e-07)

| eps | direct e % | direct label | shifted e % | shifted label | fp64 e % |
|---:|---:|---|---:|---|---:|
| 3e-02 | -1.056 | PASS_5PCT | -1.101 | PASS_5PCT | 0.00e+00 |
| 2e-02 | 0.296 | PASS_1PCT | 0.560 | PASS_1PCT | 0.00e+00 |
| 1e-02 | -4.859 | PASS_5PCT | 0.560 | PASS_1PCT | 0.00e+00 |
| 5e-03 | -5.827 | FAIL | 0.560 | PASS_1PCT | 0.00e+00 |
| 3e-03 | 16.675 | FAIL | 0.560 | PASS_1PCT | 1.20e-10 |
| 2e-03 | 1.573 | PASS_5PCT | 0.560 | PASS_1PCT | 1.20e-10 |
| 1e-03 | -100.000 | FAIL_STALL | 0.560 | PASS_1PCT | 1.20e-10 |
| 5e-04 | -100.000 | FAIL_STALL | 0.560 | PASS_1PCT | 1.20e-10 |
| 3e-04 | -100.000 | FAIL_STALL | -0.489 | PASS_1PCT | 0.00e+00 |
| 1e-04 | -100.000 | FAIL_STALL | 0.167 | PASS_1PCT | -1.20e-10 |
| 3e-05 | -100.000 | FAIL_STALL | -0.161 | PASS_1PCT | 1.56e-09 |
| 1e-05 | -100.000 | FAIL_STALL | 0.658 | PASS_1PCT | 4.79e-10 |
| 1e-06 | -100.000 | FAIL_STALL | -1.799 | PASS_5PCT | -2.27e-08 |

### anchor_L40 per-amplitude table (tau-0.5 = 6.182e-07)

| eps | direct e % | direct label | shifted e % | shifted label | fp64 e % |
|---:|---:|---|---:|---|---:|
| 3e-02 | -0.752 | PASS_1PCT | -1.996 | PASS_5PCT | 0.00e+00 |
| 2e-02 | -1.092 | PASS_5PCT | -1.996 | PASS_5PCT | 0.00e+00 |
| 1e-02 | -0.412 | PASS_1PCT | -1.996 | PASS_5PCT | 0.00e+00 |
| 5e-03 | 5.926 | FAIL | -1.996 | PASS_5PCT | 0.00e+00 |
| 3e-03 | 0.656 | PASS_1PCT | -2.625 | PASS_5PCT | 0.00e+00 |
| 2e-03 | 12.692 | FAIL | -1.053 | PASS_5PCT | 0.00e+00 |
| 1e-03 | -100.000 | FAIL_STALL | -1.053 | PASS_5PCT | 0.00e+00 |
| 5e-04 | -100.000 | FAIL_STALL | -1.053 | PASS_5PCT | -1.80e-10 |
| 3e-04 | -100.000 | FAIL_STALL | -1.839 | PASS_5PCT | 7.18e-10 |
| 1e-04 | -100.000 | FAIL_STALL | 0.126 | PASS_1PCT | -1.80e-10 |
| 3e-05 | -100.000 | FAIL_STALL | -1.839 | PASS_5PCT | 1.44e-09 |
| 1e-05 | -100.000 | FAIL_STALL | -0.611 | PASS_1PCT | 3.77e-09 |
| 1e-06 | -100.000 | FAIL_STALL | -3.374 | PASS_5PCT | 5.10e-08 |

### res2e6_L40 per-amplitude table (tau-0.5 = 3.600e-06)

| eps | direct e % | direct label | shifted e % | shifted label | fp64 e % |
|---:|---:|---|---:|---|---:|
| 3e-02 | 0.184 | PASS_1PCT | 0.181 | PASS_1PCT | 0.00e+00 |
| 2e-02 | -0.658 | PASS_1PCT | 0.145 | PASS_1PCT | 0.00e+00 |
| 1e-02 | 0.834 | PASS_1PCT | 0.145 | PASS_1PCT | 0.00e+00 |
| 5e-03 | 0.901 | PASS_1PCT | 0.145 | PASS_1PCT | 0.00e+00 |
| 3e-03 | 2.845 | PASS_5PCT | 0.169 | PASS_1PCT | 0.00e+00 |
| 2e-03 | 3.993 | PASS_5PCT | 0.096 | PASS_1PCT | -3.08e-11 |
| 1e-03 | 3.911 | PASS_5PCT | 0.096 | PASS_1PCT | 3.08e-11 |
| 5e-04 | 3.993 | PASS_5PCT | 0.096 | PASS_1PCT | -6.17e-11 |
| 3e-04 | -100.000 | FAIL_STALL | 0.174 | PASS_1PCT | -9.25e-11 |
| 1e-04 | -100.000 | FAIL_STALL | 0.174 | PASS_1PCT | 0.00e+00 |
| 3e-05 | -100.000 | FAIL_STALL | 0.158 | PASS_1PCT | -2.78e-10 |
| 1e-05 | -100.000 | FAIL_STALL | 0.190 | PASS_1PCT | 1.63e-09 |
| 1e-06 | -100.000 | FAIL_STALL | 0.095 | PASS_1PCT | -2.06e-08 |

### X17 archived-ladder reproduction (single-column direct + fp64 arms)

- source: `docs/suboff_accuracy/X17_fp32_viscosity_recovery.json`; 36 points; max |e_recomputed - e_archived| = 0.000e+00

## 2. Full-step periodic shear wave (collision + streaming, mean flow u_in present)

``e_vs_fp64 = slope_arm / slope_fp64 - 1`` on the same window (the shear mode carries both hydrodynamic and kinetic content; the ratio removes the shared mode mixture).

| config | amp | arm | steps | slope (1/step) | tail ratio | e_vs_fp64 % | label |
|---|---:|---|---:|---:|---:|---:|---|
| res2e6_L40 | 0.03 | direct | 3000 | -2.3004e-07 | 0.987220 | 29.2930 | FAIL |
| res2e6_L40 | 0.03 | shifted | 3000 | -1.7893e-07 | 0.987368 | 0.5674 | PASS_1PCT |
| res2e6_L40 | 0.03 | fp64 | 3000 | -1.7792e-07 | 0.987369 | 0.0000 | PASS_1PCT |
| res2e6_L40 | 0.01 | direct | 3000 | -3.6754e-07 | 0.986820 | 106.5743 | FAIL_STALL |
| res2e6_L40 | 0.01 | shifted | 3000 | -1.7971e-07 | 0.987365 | 1.0071 | PASS_5PCT |
| res2e6_L40 | 0.01 | fp64 | 3000 | -1.7792e-07 | 0.987369 | 0.0000 | PASS_1PCT |
| anchor_L40 | 0.03 | direct | 3000 | -3.6665e-08 | 0.987827 | 55.9090 | FAIL |
| anchor_L40 | 0.03 | shifted | 3000 | -2.3021e-08 | 0.987863 | -2.1077 | PASS_5PCT |
| anchor_L40 | 0.03 | fp64 | 3000 | -2.3517e-08 | 0.987863 | 0.0000 | PASS_1PCT |
| anchor_L40 | 0.01 | direct | 3000 | 6.3306e-08 | 0.988122 | -369.1947 | FAIL_STALL |
| anchor_L40 | 0.01 | shifted | 3000 | -2.2915e-08 | 0.987867 | -2.5610 | PASS_5PCT |
| anchor_L40 | 0.01 | fp64 | 3000 | -2.3517e-08 | 0.987863 | 0.0000 | PASS_1PCT |
| anchor_L60 | 0.03 | direct | 3000 | -3.8592e-08 | 0.987814 | -2.3451 | PASS_5PCT |
| anchor_L60 | 0.03 | shifted | 3000 | -3.8653e-08 | 0.987813 | -2.1913 | PASS_5PCT |
| anchor_L60 | 0.03 | fp64 | 3000 | -3.9519e-08 | 0.987812 | 0.0000 | PASS_1PCT |
| anchor_L60 | 0.01 | direct | 3000 | 8.9832e-08 | 0.988204 | -327.3141 | FAIL_STALL |
| anchor_L60 | 0.01 | shifted | 3000 | -4.0266e-08 | 0.987809 | 1.8919 | PASS_5PCT |
| anchor_L60 | 0.01 | fp64 | 3000 | -3.9519e-08 | 0.987812 | 0.0000 | PASS_1PCT |

## 3. Summary (programmatic)

- n_configs: 12
- n_eps: 13
- max_abs_e_param_all: 0.011706181135376692
- direct_max_abs_e_all: 1.6453536515454736
- shifted_max_abs_e_all: 0.033741338536816934
- direct_cells_over_5pct: 58
- shifted_cells_over_5pct: 0
- direct_cells_stall: 44
- shifted_cells_stall: 0
- fp64_max_abs_e_all: 5.100469424590415e-08
- anchor_L60: `{"e_param": -0.003670648488569239, "direct_e_at_3e-3": 0.16674604954673278, "direct_e_at_1e-3": -1.0, "shifted_e_at_3e-3": 0.005598834261898222, "shifted_e_at_1e-3": 0.005598795110407506, "direct_max_abs_e": 1.0, "shifted_max_abs_e": 0.017992738749263326}`
- x17_reproduction_max_abs_diff: 0.0
- x17_reproduction_points: 36
- shear_summary:
  - res2e6_L40|amp=3e-02 direct: e_vs_fp64 = 29.2930% (FAIL)
  - res2e6_L40|amp=3e-02 shifted: e_vs_fp64 = 0.5674% (PASS_1PCT)
  - res2e6_L40|amp=3e-02 fp64: e_vs_fp64 = 0.0000% (PASS_1PCT)
  - res2e6_L40|amp=1e-02 direct: e_vs_fp64 = 106.5743% (FAIL_STALL)
  - res2e6_L40|amp=1e-02 shifted: e_vs_fp64 = 1.0071% (PASS_5PCT)
  - res2e6_L40|amp=1e-02 fp64: e_vs_fp64 = 0.0000% (PASS_1PCT)
  - anchor_L40|amp=3e-02 direct: e_vs_fp64 = 55.9090% (FAIL)
  - anchor_L40|amp=3e-02 shifted: e_vs_fp64 = -2.1077% (PASS_5PCT)
  - anchor_L40|amp=3e-02 fp64: e_vs_fp64 = 0.0000% (PASS_1PCT)
  - anchor_L40|amp=1e-02 direct: e_vs_fp64 = -369.1947% (FAIL_STALL)
  - anchor_L40|amp=1e-02 shifted: e_vs_fp64 = -2.5610% (PASS_5PCT)
  - anchor_L40|amp=1e-02 fp64: e_vs_fp64 = 0.0000% (PASS_1PCT)
  - anchor_L60|amp=3e-02 direct: e_vs_fp64 = -2.3451% (PASS_5PCT)
  - anchor_L60|amp=3e-02 shifted: e_vs_fp64 = -2.1913% (PASS_5PCT)
  - anchor_L60|amp=3e-02 fp64: e_vs_fp64 = 0.0000% (PASS_1PCT)
  - anchor_L60|amp=1e-02 direct: e_vs_fp64 = -327.3141% (FAIL_STALL)
  - anchor_L60|amp=1e-02 shifted: e_vs_fp64 = 1.8919% (PASS_5PCT)
  - anchor_L60|amp=1e-02 fp64: e_vs_fp64 = 0.0000% (PASS_1PCT)

## 4. Scope and limits

- Operator probe and periodic-box arithmetic only: no hull, no inflow/outflow/wall boundary conditions, no C_T, no resistance reference. The boundary treatment of the shifted state is not tested here.
- The shifted representation stores `d = f - f_ref` instead of `f`; the production boundary conditions (inlet/outlet/bounce-back walls) are written for the full population `f = f_ref + d` and were not ported in this proposal (new files only; existing files unchanged).
- The direct-arm errors in the rounding-dominated amplitude range are non-monotone and window-sensitive (X58); the shifted arm is stable across the windows tested here and across the 13-point amplitude ladder.
- Same-executor limitation: independent review pending.

