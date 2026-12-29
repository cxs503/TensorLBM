# X21 — Implied-Reynolds and two-viscosity bookkeeping audit

Status: static audit of archived records. No solver run, no new resistance coefficient, no physical validation claim.

## 1. Scope and frozen inputs

| Item | Value | Source |
|---|---:|---|
| Frozen anchor Reynolds number | 11647000 | reconstructed from the benchmark case conventions |
| Frozen anchor total coefficient | 0.003142 | `docs/suboff_accuracy/SP0_analysis.json` |
| Form factor (1+k) | 1.075 | frozen protocol input |
| Friction line | `C_F = 0.075 / (log10(Re) - 2)^2` | ITTC-1957 |
| Consistency band | 0.5 to 2 | predeclared ratio band |

## 2. Method

Every JSON record in the declared source globs is walked; each occurrence of a total resistance coefficient becomes one row bound to a JSON pointer. Component coefficients (friction, pressure), reference coefficients and percentage fields are excluded by key. Row context (declared Reynolds number, collision Reynolds number, lattice speed, hull length, viscosities, relaxation time, wall-model applicability bounds) is merged from the row's own node, its ancestors, the ancestors' configuration-like blocks and finally a document-level fallback, and the pointer of every inherited field is recorded.

Each row is then compared with `(1+k) C_F` at the declared Reynolds number, at the collision Reynolds number and at the frozen anchor, and the line is inverted to give an implied Reynolds number.

## 3. Anchor self-check and method calibration

| Quantity | Value |
|---|---:|
| Reference coefficient | 0.003142 |
| Frozen Reynolds number | 11647000 |
| Reynolds number implied by the reference | 11630818.21 |
| Relative error | 0.00138935 |
| Within one percent | true |
| Inversion amplification at the anchor | 5.832 |
| Friction line at the anchor | 0.003141251097 |
| Reference over line at the anchor | 1.00024 |
| Calibration reference points | 24 |
| Calibration maximum relative error | 1.77197 |
| Calibration median relative error | 0.322677 |

### Calibration points

| Source | C_T pointer | Re | C_T | Re implied | Relative error | Implied (1+k) |
|---|---|---:|---:|---:|---:|---:|
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P1/points/5.92/CT` | 1.16473e+07 | 0.00314207 | 1.16294e+07 | 0.00153491 | 1.07528 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P1/points/10.00/CT` | 1.96744e+07 | 0.00305156 | 1.3808e+07 | 0.298176 | 1.14028 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P1/points/11.84/CT` | 2.32945e+07 | 0.00299197 | 1.5526e+07 | 0.333492 | 1.14921 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P1/points/13.92/CT` | 2.73868e+07 | 0.0029358 | 1.73975e+07 | 0.36475 | 1.15737 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P1/points/16.00/CT` | 3.14791e+07 | 0.00283928 | 2.13215e+07 | 0.322677 | 1.14435 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P1/points/17.99/CT` | 3.53943e+07 | 0.00271342 | 2.82486e+07 | 0.201888 | 1.11398 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P2/points/5.92/CT` | 1.16473e+07 | 0.00314207 | 1.16294e+07 | 0.00153491 | 1.07528 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P2/points/10.00/CT` | 1.96744e+07 | 0.00305156 | 1.3808e+07 | 0.298176 | 1.14028 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P2/points/11.84/CT` | 2.32945e+07 | 0.00299197 | 1.5526e+07 | 0.333492 | 1.14921 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P2/points/13.92/CT` | 2.73868e+07 | 0.0029358 | 1.73975e+07 | 0.36475 | 1.15737 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P2/points/16.00/CT` | 3.14791e+07 | 0.00283928 | 2.13215e+07 | 0.322677 | 1.14435 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P2/points/17.99/CT` | 3.53943e+07 | 0.00271342 | 2.82486e+07 | 0.201888 | 1.11398 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P3/points/5.92/CT` | 1.16473e+07 | 0.00314207 | 1.16294e+07 | 0.00153491 | 1.07528 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P3/points/10.00/CT` | 1.96744e+07 | 0.00305156 | 1.3808e+07 | 0.298176 | 1.14028 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P3/points/11.84/CT` | 2.32945e+07 | 0.00299197 | 1.5526e+07 | 0.333492 | 1.14921 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P3/points/13.92/CT` | 2.73868e+07 | 0.0029358 | 1.73975e+07 | 0.36475 | 1.15737 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P3/points/16.00/CT` | 3.14791e+07 | 0.00283928 | 2.13215e+07 | 0.322677 | 1.14435 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P3/points/17.99/CT` | 3.53943e+07 | 0.00271342 | 2.82486e+07 | 0.201888 | 1.11398 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P4/points/5.92/CT` | 1.16473e+07 | 0.0031403 | 1.16676e+07 | 0.00174185 | 1.07468 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P4/points/10.00/CT` | 1.96744e+07 | 0.00305317 | 1.37648e+07 | 0.300373 | 1.14089 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P4/points/11.84/CT` | 2.32945e+07 | 0.00298682 | 1.56869e+07 | 0.326582 | 1.14723 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P4/points/13.92/CT` | 2.73868e+07 | 0.00292376 | 1.78347e+07 | 0.348784 | 1.15262 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P4/points/16.00/CT` | 3.14791e+07 | 0.00283915 | 2.13273e+07 | 0.322494 | 1.1443 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/reference_recomputation/paths/P4/points/17.99/CT` | 3.53943e+07 | 0.00224578 | 9.81119e+07 | 1.77197 | 0.921986 |

Implied form factor over the calibration points: 0.921986 to 1.15737 against the frozen 1.075.

Reference-transcription disagreement bounds the calibration: at Re=3.53943e+07 the 4 stored transcription paths differ by 20.8%, while at Re=3.14791e+07 they differ by 0.00439%.

### Reference transcription spread at equal Reynolds number

| Re | Paths | C_T min | C_T max | Relative spread |
|---:|---:|---:|---:|---:|
| 1.16473e+07 | 4 | 0.0031403 | 0.00314207 | 0.000561885 |
| 1.96744e+07 | 4 | 0.00305156 | 0.00305317 | 0.000529957 |
| 2.32945e+07 | 4 | 0.00298682 | 0.00299197 | 0.0017264 |
| 2.73868e+07 | 4 | 0.00292376 | 0.0029358 | 0.0041187 |
| 3.14791e+07 | 4 | 0.00283915 | 0.00283928 | 4.38746e-05 |
| 3.53943e+07 | 4 | 0.00224578 | 0.00271342 | 0.208235 |

## 4. Corpus

| Quantity | Value |
|---|---:|
| files_scanned | 89 |
| parse_failures | 0 |
| rows | 94 |
| simulation_rows | 70 |
| reference_rows | 24 |
| context_free_rows | 0 |
| simulation_source_files | 7 |
| distinct_run_ids | 4 |
| rows_below_credibility_floor | 5 |
| force_only_files | 9 |
| rows_excluded_by_path | 0 |

Rows are estimator-level, not run-level: one archived run can contribute
several rows (control-volume observer, wall-traction observer, window mean,
re-derived report values). `distinct_run_ids` counts the archived runs that
identify themselves with a run identifier.

| Verdict | Rows |
|---|---:|
| above_line_at_declared_re | 54 |
| consistent_with_collision_re | 3 |
| consistent_with_declared_re | 4 |
| no_positive_ct | 9 |

Files that store a mean resistance force but no total coefficient (not convertible here without a normalization convention):

- `docs/evidence/suboff-nested-l90-v3-rejected-r1.json`
- `docs/evidence/suboff-nested-v14-crosses-v32-failure-window-r1.json`
- `docs/evidence/suboff-nested-v20-l90-longtime-sensitivity-r1.json`
- `docs/evidence/suboff-nested-v33-cs010-longtime-rejected-r1.json`
- `docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json`
- `docs/evidence/suboff-v37-native-float32-re1m-rejected-r1.json`
- `docs/evidence/suboff-v8-equivalent-l150-rejected-r1.json`
- `docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json`
- `docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json`

## 5. Preregistered predictions

### sign_prediction

- Statement: every simulation record declaring Re >= 1e6 sits above the line at its declared Re
- Records evaluated: 59
- Confirmed: true
- Violations: 0

### ladder_prediction

- Statement: every record exposing both Reynolds numbers has collision/declared < 1e-2
- Records evaluated: 68
- Confirmed: true
- Violations: 0

### low_re_control

- Statement: records declaring Re <= 1e4 stay within a factor 5 of their own line
- Records evaluated: 2
- Evaluable: false
- Control ratio range: 0.972071 to 0.972071
- Violations: 0

## 6. Simulation rows

| Source | C_T pointer | C_T | Re declared | Re collision | Re coll/Re decl | C_T/line(decl) | C_T/line(coll) | Re implied | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/ct_time_series/*/ct_cv` | 0.078146 | 1.16473e+07 | 100000 | 0.00858571 | 24.8774 | 8.72327 | 1036.9 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/ct_time_series/*/ct_wall_total` | -0.185863 | 1.16473e+07 | 100000 | 0.00858571 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/result/Ct_cv` | 0.111808 | 1.16473e+07 | 100000 | 0.00858571 | 35.5935 | 12.4809 | 706.607 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/result/Ct_wall_total` | -0.116828 | 1.16473e+07 | 100000 | 0.00858571 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/result/drag_stationarity/mean` | 0.111808 | 1.16473e+07 | 100000 | 0.00858571 | 35.5935 | 12.4809 | 706.607 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/ct_time_series/*/ct_cv` | 0.107666 | 1.16473e+07 | 100000 | 0.00858571 | 34.275 | 12.0185 | 733.429 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/ct_time_series/*/ct_wall_total` | -0.193006 | 1.16473e+07 | 100000 | 0.00858571 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/result/Ct_cv` | 0.0781502 | 1.16473e+07 | 100000 | 0.00858571 | 24.8788 | 8.72374 | 1036.84 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/result/Ct_wall_total` | 0.0668516 | 1.16473e+07 | 100000 | 0.00858571 | 21.2819 | 7.46251 | 1253.7 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/result/drag_stationarity/mean` | 0.0800198 | 1.16473e+07 | 100000 | 0.00858571 | 25.474 | 8.93245 | 1008.73 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/ct_time_series/*/ct_cv` | 0.106445 | 2.32945e+07 | 100000 | 0.00429285 | 38.033 | 11.8822 | 741.833 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/ct_time_series/*/ct_wall_total` | -0.203277 | 2.32945e+07 | 100000 | 0.00429285 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/result/Ct_cv` | 0.074925 | 2.32945e+07 | 100000 | 0.00429285 | 26.7708 | 8.36372 | 1089.79 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/result/Ct_wall_total` | 0.0311763 | 2.32945e+07 | 100000 | 0.00429285 | 11.1393 | 3.48014 | 4056.35 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/result/drag_stationarity/mean` | 0.0763743 | 2.32945e+07 | 100000 | 0.00429285 | 27.2886 | 8.5255 | 1065.25 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/ct_time_series/*/ct_cv` | 0.0964801 | 3.14791e+07 | 100000 | 0.00317671 | 36.1727 | 10.7699 | 820.629 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/ct_time_series/*/ct_wall_total` | -0.211677 | 3.14791e+07 | 100000 | 0.00317671 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/result/Ct_cv` | 0.0358753 | 3.14791e+07 | 100000 | 0.00317671 | 13.4505 | 4.00468 | 3155.9 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/result/Ct_wall_total` | 0.0117257 | 3.14791e+07 | 100000 | 0.00317671 | 4.39625 | 1.30892 | 41898.4 | consistent_with_collision_re |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/result/drag_stationarity/mean` | 0.0954846 | 3.14791e+07 | 100000 | 0.00317671 | 35.7995 | 10.6587 | 829.66 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/0/Ct_sim_cv` | 0.0781502 | 1.16473e+07 | 100000 | 0.00858571 | 24.8788 | 8.72374 | 1036.84 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/0/Ct_sim_cv_post_warmup` | 0.0879899 | 1.16473e+07 | 100000 | 0.00858571 | 28.0112 | 9.82213 | 906.222 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/0/Ct_sim_wall_traction` | 0.0668516 | 1.16473e+07 | 100000 | 0.00858571 | 21.2819 | 7.46251 | 1253.7 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/0/Ct_sim_wall_traction_post_warmup` | 0.0412658 | 1.16473e+07 | 100000 | 0.00858571 | 13.1368 | 4.60642 | 2499.09 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/0/Ct_sim_primary` | 0.0879899 | 1.16473e+07 | 100000 | 0.00858571 | 28.0112 | 9.82213 | 906.222 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/0/CT_hybrid_M4` | 0.0836153 | 1.16473e+07 | 100000 | 0.00858571 | 26.6186 | 9.3338 | 959.304 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/1/Ct_sim_cv` | 0.074925 | 2.32945e+07 | 100000 | 0.00429285 | 26.7708 | 8.36372 | 1089.79 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/1/Ct_sim_cv_post_warmup` | 0.0856319 | 2.32945e+07 | 100000 | 0.00429285 | 30.5964 | 9.55891 | 933.952 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/1/Ct_sim_wall_traction` | 0.0311763 | 2.32945e+07 | 100000 | 0.00429285 | 11.1393 | 3.48014 | 4056.35 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/1/Ct_sim_wall_traction_post_warmup` | 0.0208915 | 2.32945e+07 | 100000 | 0.00429285 | 7.46457 | 2.33208 | 9214.88 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/1/Ct_sim_primary` | 0.0856319 | 2.32945e+07 | 100000 | 0.00429285 | 30.5964 | 9.55891 | 933.952 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/1/CT_hybrid_M4` | 0.0808054 | 2.32945e+07 | 100000 | 0.00429285 | 28.8719 | 9.02014 | 997.432 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/2/Ct_sim_cv` | 0.0358753 | 3.14791e+07 | 100000 | 0.00317671 | 13.4505 | 4.00468 | 3155.9 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/2/Ct_sim_cv_post_warmup` | 0.0657192 | 3.14791e+07 | 100000 | 0.00317671 | 24.6397 | 7.3361 | 1281.19 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/2/Ct_sim_wall_traction` | 0.0117257 | 3.14791e+07 | 100000 | 0.00317671 | 4.39625 | 1.30892 | 41898.4 | consistent_with_collision_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/2/Ct_sim_wall_traction_post_warmup` | 0.00413217 | 3.14791e+07 | 100000 | 0.00317671 | 1.54925 | 0.461265 | 2.61329e+06 | consistent_with_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/2/Ct_sim_primary` | 0.0657192 | 3.14791e+07 | 100000 | 0.00317671 | 24.6397 | 7.3361 | 1281.19 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/2/CT_hybrid_M4` | 0.0595636 | 3.14791e+07 | 100000 | 0.00317671 | 22.3318 | 6.64896 | 1456.94 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/3/Ct_sim_cv` | 0.111808 | 1.16473e+07 | 100000 | 0.00858571 | 35.5935 | 12.4809 | 706.607 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/3/Ct_sim_cv_post_warmup` | 0.0930299 | 1.16473e+07 | 100000 | 0.00858571 | 29.6157 | 10.3847 | 852.99 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/3/Ct_sim_wall_traction` | -0.116828 | 1.16473e+07 | 100000 | 0.00858571 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/3/Ct_sim_wall_traction_post_warmup` | -0.0661387 | 1.16473e+07 | 100000 | 0.00858571 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/3/Ct_sim_primary` | 0.0930299 | 1.16473e+07 | 100000 | 0.00858571 | 29.6157 | 10.3847 | 852.99 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/solver_runs/3/CT_hybrid_M4` | 0.0677863 | 1.16473e+07 | 100000 | 0.00858571 | 21.5795 | 7.56685 | 1231.96 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/0/Ct_sim_cv` | 0.0781502 | 1.16473e+07 | 100000 | 0.00858571 | 24.8788 | 8.72374 | 1036.84 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/0/Ct_sim_cv_post_warmup` | 0.0879899 | 1.16473e+07 | 100000 | 0.00858571 | 28.0112 | 9.82213 | 906.222 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/0/Ct_sim_wall_traction` | 0.0668516 | 1.16473e+07 | 100000 | 0.00858571 | 21.2819 | 7.46251 | 1253.7 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/0/Ct_sim_wall_traction_post_warmup` | 0.0412658 | 1.16473e+07 | 100000 | 0.00858571 | 13.1368 | 4.60642 | 2499.09 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/0/Ct_sim_primary` | 0.0879899 | 1.16473e+07 | 100000 | 0.00858571 | 28.0112 | 9.82213 | 906.222 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/0/CT_hybrid_M4` | 0.0836153 | 1.16473e+07 | 100000 | 0.00858571 | 26.6186 | 9.3338 | 959.304 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/1/Ct_sim_cv` | 0.074925 | 2.32945e+07 | 100000 | 0.00429285 | 26.7708 | 8.36372 | 1089.79 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/1/Ct_sim_cv_post_warmup` | 0.0856319 | 2.32945e+07 | 100000 | 0.00429285 | 30.5964 | 9.55891 | 933.952 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/1/Ct_sim_wall_traction` | 0.0311763 | 2.32945e+07 | 100000 | 0.00429285 | 11.1393 | 3.48014 | 4056.35 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/1/Ct_sim_wall_traction_post_warmup` | 0.0208915 | 2.32945e+07 | 100000 | 0.00429285 | 7.46457 | 2.33208 | 9214.88 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/1/Ct_sim_primary` | 0.0856319 | 2.32945e+07 | 100000 | 0.00429285 | 30.5964 | 9.55891 | 933.952 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/1/CT_hybrid_M4` | 0.0808054 | 2.32945e+07 | 100000 | 0.00429285 | 28.8719 | 9.02014 | 997.432 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/2/Ct_sim_cv` | 0.0358753 | 3.14791e+07 | 100000 | 0.00317671 | 13.4505 | 4.00468 | 3155.9 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/2/Ct_sim_cv_post_warmup` | 0.0657192 | 3.14791e+07 | 100000 | 0.00317671 | 24.6397 | 7.3361 | 1281.19 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/2/Ct_sim_wall_traction` | 0.0117257 | 3.14791e+07 | 100000 | 0.00317671 | 4.39625 | 1.30892 | 41898.4 | consistent_with_collision_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/2/Ct_sim_wall_traction_post_warmup` | 0.00413217 | 3.14791e+07 | 100000 | 0.00317671 | 1.54925 | 0.461265 | 2.61329e+06 | consistent_with_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/2/Ct_sim_primary` | 0.0657192 | 3.14791e+07 | 100000 | 0.00317671 | 24.6397 | 7.3361 | 1281.19 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/primary_runs/2/CT_hybrid_M4` | 0.0595636 | 3.14791e+07 | 100000 | 0.00317671 | 22.3318 | 6.64896 | 1456.94 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/diagnostic_runs/0/Ct_sim_cv` | 0.111808 | 1.16473e+07 | 100000 | 0.00858571 | 35.5935 | 12.4809 | 706.607 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/diagnostic_runs/0/Ct_sim_cv_post_warmup` | 0.0930299 | 1.16473e+07 | 100000 | 0.00858571 | 29.6157 | 10.3847 | 852.99 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/diagnostic_runs/0/Ct_sim_wall_traction` | -0.116828 | 1.16473e+07 | 100000 | 0.00858571 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/diagnostic_runs/0/Ct_sim_wall_traction_post_warmup` | -0.0661387 | 1.16473e+07 | 100000 | 0.00858571 | null | null | null | no_positive_ct |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/diagnostic_runs/0/Ct_sim_primary` | 0.0930299 | 1.16473e+07 | 100000 | 0.00858571 | 29.6157 | 10.3847 | 852.99 | above_line_at_declared_re |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `/diagnostic_runs/0/CT_hybrid_M4` | 0.0677863 | 1.16473e+07 | 100000 | 0.00858571 | 21.5795 | 7.56685 | 1231.96 | above_line_at_declared_re |
| `docs/evidence/suboff-d3q19-mrt-bounceback-r1.json` | `/ct_time_series/*/ct` | 0.864864 | 200 | null | null | 0.972071 | null | 201.987 | consistent_with_declared_re |
| `docs/evidence/suboff-d3q19-mrt-wallfunction-admitted-r1.json` | `/ct_time_series/*/ct` | 0.864864 | 200 | null | null | 0.972071 | null | 201.987 | consistent_with_declared_re |

## 7. Wall-model applicability and relaxation-time bookkeeping

| Source | C_T pointer | y+ bounds | y+ mean | y+ max | y+ min | tau | tau from collision nu | binary32 levels | violations | rejected fraction |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/ct_time_series/*/ct_cv` | [30, 5000] | 7692.36 | 23145.7 | 10.7223 | 0.500054 | 0.500054 | 905.97 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/ct_time_series/*/ct_wall_total` | [30, 5000] | 7692.36 | 23145.7 | 10.7223 | 0.500054 | 0.500054 | 905.97 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/result/Ct_cv` | [30, 5000] | 7692.36 | 23145.7 | 10.7223 | 0.500054 | 0.500054 | 905.97 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/result/Ct_wall_total` | [30, 5000] | 7692.36 | 23145.7 | 10.7223 | 0.500054 | 0.500054 | 905.97 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/result/drag_stationarity/mean` | [30, 5000] | 7692.36 | 23145.7 | 10.7223 | 0.500054 | 0.500054 | 905.97 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/ct_time_series/*/ct_cv` | [30, 5000] | 5519.16 | 15064.6 | 5.88501 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/ct_time_series/*/ct_wall_total` | [30, 5000] | 5519.16 | 15064.6 | 5.88501 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/result/Ct_cv` | [30, 5000] | 5519.16 | 15064.6 | 5.88501 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/result/Ct_wall_total` | [30, 5000] | 5519.16 | 15064.6 | 5.88501 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/result/drag_stationarity/mean` | [30, 5000] | 5519.16 | 15064.6 | 5.88501 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/ct_time_series/*/ct_cv` | [30, 5000] | 10526.7 | 25823.3 | 10.1172 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/ct_time_series/*/ct_wall_total` | [30, 5000] | 10526.7 | 25823.3 | 10.1172 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/result/Ct_cv` | [30, 5000] | 10526.7 | 25823.3 | 10.1172 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/result/Ct_wall_total` | [30, 5000] | 10526.7 | 25823.3 | 10.1172 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/result/drag_stationarity/mean` | [30, 5000] | 10526.7 | 25823.3 | 10.1172 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/ct_time_series/*/ct_cv` | [30, 5000] | 13410.5 | 16762.5 | 8.88921 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/ct_time_series/*/ct_wall_total` | [30, 5000] | 13410.5 | 16762.5 | 8.88921 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/result/Ct_cv` | [30, 5000] | 13410.5 | 16762.5 | 8.88921 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/result/Ct_wall_total` | [30, 5000] | 13410.5 | 16762.5 | 8.88921 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/result/drag_stationarity/mean` | [30, 5000] | 13410.5 | 16762.5 | 8.88921 | 0.500072 | 0.500072 | 1207.96 | y_plus_max_above_declared_upper_bound; y_plus_min_below_declared_lower_bound; y_plus_mean_outside_declared_bounds | 0 |

## 8. Note counts

| Note | Rows |
|---|---:|
| declared_steps_below_credibility_floor | 5 |
| implied_reynolds_below_ittc_validity_range | 59 |
| record_declares_no_physical_validation | 2 |
| reference_point_without_simulation_context | 24 |
| series_mean_over_all_stored_samples | 10 |
| wall_model_mediated_consistency_collision_re_far_below_declared | 2 |

## 9. Interpretation limits

- The implied Reynolds number inverts a high-Reynolds friction line; below its validity range it is a monotone diagnostic, not a physical Reynolds number.
- The inversion amplifies a relative coefficient error by the reported per-row amplification factor, so implied Reynolds numbers are less precise than the coefficient ratios.
- The form factor is frozen at the protocol value; the reference ladder shows that it does not track the stored experimental coefficients away from the anchor, so implied Reynolds numbers away from the anchor carry a systematic bias reported in the calibration table.
- The stored reference ladder disagrees with itself at the highest speed; that disagreement, not the inversion, dominates the maximum calibration error.
- Rows are estimator-level; several rows can describe the same archived run.
- A declared Reynolds number taken from a document-level fallback can be a nominal target rather than the Reynolds number of the row; such rows are flagged.
- The form factor is frozen at the protocol value and is not a fitted quantity; no record is re-fitted here.
- Records with different reference-area conventions are not compared with each other; only ratios against the friction line are used.
- Series means are reported for bookkeeping only; no stationarity claim is made and no stationarity criterion is recomputed.
- No solver was run, so no new resistance coefficient is produced.
