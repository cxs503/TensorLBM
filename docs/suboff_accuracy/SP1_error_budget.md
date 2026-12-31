# SP1 error budget - SUBOFF AFF-1 total resistance

Generated 2026-12-31T13:45:01Z by `tools/suboff_accuracy/sp1_build_budget.py` (all numbers injected from the named source files).

Target: Re = 1.16473e+07, C_T_exp = 0.00314206627, gate |error| <= 5.0%.

Rows: 16; blocked by the period-2 instability: 4.

Evidence grades: A same-configuration control, B cross-configuration inference, C literature or single source. Status: quantified / partially_quantified / blocked / untested.

| id | source | lanes | grade | CH verdict | status | quantified | direction | magnitude (% of C_T_exp) |
|---|---|---|---|---|---|---|---|---|
| R01 | solver instability: period-2 (Nyquist) mode - BLOCKING | SP0, H3-r2, CH-H3 r2b, CH-SP0 r2, SP1 micro-runs | A | CONFIRMED (CH-H3 K1/K2/K4/K5/K6; CH-SP0 S0-A1) | blocked | every measured configuration is non-stationary with a dominant period of 2 steps; the alternating C_T samples are 2 to 3 orders of magnitude above the target | undefined (the mean of an alternating signal) | not derivable |
| R02 | statistical estimator: CI95 by flow-through blocks | X100, X107, X112 | B | NO_CH (X-lane audits: X107 request_changes, X112 request_changes); the H6 lane is void (CH-H6-r2) and is not used | partially_quantified | coverage of the CI95 estimator on synthetic series is below nominal in part of the design space | none on the mean; the reported CI95 can be too narrow | not derivable |
| R03 | stationarity gate implementation (fail-open history) | X192, X191 | A | NO_CH (mutation replay on the tool itself) | quantified | the old gate CLI accepted every mutated (invalid) input; the fixed gate must be the only one used | indirect: a non-stationary run can be labelled stationary | not derivable |
| R04 | resolution L / grid convergence | H1, CH-H1, H5-r2, CH-H5-r3, H8, CH-H8 | A (cell counts) / B (mesh-source deltas at Re=1000) | CONFIRMED (CH-H1 5/5; CH-H5-r3 K2/K4; CH-H8 C9/C11) | blocked | cell counts are exact; the C_T sensitivity to L at the main anchor is not measured | unknown | not derivable |
| R05 | wall model / viscosity floor | H2, CH-H2 | B (archived records, one configuration each, raw histories absent) | CONFIRMED for the C_T values (CH-H2 A1/A3/A7); UNVERIFIABLE for stationarity (A2/A4/A8); REFUTED for the 19x comparison (A5) | quantified | the only stationary archived arm (L=60, nu_floor=1e-3) over-predicts by 244%; the next lower floor is non-stationary | over-prediction at nu_floor=1e-3 (wall-law viscosity far above the physical value) | 244.488 |
| R06 | Mach-number compressibility | H3-r2, CH-H3 r2b | A | CONFIRMED with qualification (CH-H3 K5: only Ma=0.1 measured; K6: blocked-by-solver-instability) | blocked | only Ma=0.1 exists; Ma=0.05 jobs timed out; Ma=0.025 was never submitted | unknown (theory: O(Ma^2), about 1% at Ma=0.1 - grade C, unmeasured) | not derivable |
| R07 | viscosity precision (fp32 vs fp64) | H3-r2, CH-H3 r2b, X17, X291 | B (collision-operator precision test at the anchor tau; not a C_T run) | CH-H3 K3 PARTIALLY REFUTED (fp64 delays the onset; the 31.4% is not only mode amplitude); X17/X291: NO_CH | quantified | fp32 cannot recover the collision viscosity for tau-0.5 <= 3e-3 (stall at <= 1e-3); the main anchor needs tau-0.5 ~ 9e-7 at L=60 | fp32: viscosity error up to +17.9% at eps=3e-3 and a stalled (viscosity-free) collision below 1e-3; all fp32 evidence at eps ~ 1e-5 was taken in the stalled regime | not derivable |
| R08 | geometry fidelity (voxel staircase vs analytic surface) | H5-r2, CH-H5-r3, CH-H7, X01, X08, X100 | A (geometry checks) / B (C_T deltas at Re=1000) | CONFIRMED (CH-H5-r3 K2/K4; CH-H7 geometry rows); REFUTED: 'no finite critical L' (CH-H5-r3 K3) | partially_quantified | mesh-source C_T differences of 0.19 to 1.95% at Re=1000; block coefficient 2.2 to 2.5% off; voxel wetted area 37% above the analytic area | unknown at the main anchor (the staircase adds area but the normalisation uses the analytic area) | not derivable |
| R09 | force closure: near-cancellation of the momentum-exchange components | H2, CH-H2 | B (archived records) | CONFIRMED for the archived totals (CH-H2 A1/A3); the 19x ratio itself is REFUTED as a statistic (A5) | quantified | the total force is the small difference of two large link-force components on the staircase | amplifies any tangential-force error into C_T | not derivable |
| R10 | domain size, blockage and far-field boundary | H4 (BLOCKED), X195, SP1 E1/E7 | C (repo convention for the correction; no measurement) | NO_CH (H4 has no challenge; it produced no result) | blocked | blockage beta = 11.67% in the benchmark domain; the repo's simple correction is a factor 1.2817 that is not applied to the gate; the H4 domain ladder was never run | raw C_T is expected to be low if the simple blockage model holds (about -22%) | -21.9757 |
| R11 | initial field and warm-up | H3-r2, CH-H3 r2b, X50, SP1 (E4 not run) | A | CONFIRMED (CH-H3 K2: the alternation is present from the first post-warm-up sample); X50: the 'rest removes the transient' claim falsified at its preregistered magnitude | partially_quantified | 'not warmed up enough' is excluded; the effect of the wall-model ramp on the growth rate was not measured (E4 not run) | not a bias | not derivable |
| R12 | collision kernel: damping of grid-scale modes and ghost-moment rates | H3-r2, CH-H3 r2b, H7, CH-H7, SP1 E1 | A (MRT control) / B (damping estimate) | CONFIRMED (CH-H3 K4: MRT does not remove it; CH-H7 C03: stability order MRT > BGK; C02 REFUTED 'all operators diverge') | quantified | the kernel's viscous damping of a Nyquist mode at the H3-r2 viscosity is 3e-5 to 1e-4 per step, 2 to 3 orders of magnitude below the measured growth | the kernel cannot damp the mode; the ghost-moment rates are not the pump | not derivable |
| R13 | force observer / sampling method | SP1 E3 (E0b), H2 | A (two estimators on the same run) | NO_CH (SP1 micro-run) | quantified | the control-volume observer and the bounce-back momentum-exchange estimator show the same growing alternation | the period-2 is in the field, not in the observer | not derivable |
| R14 | external solution band (RANS: TensorFVM SST, OpenFOAM) | TensorFVM PR #1648 / #1655 (cross-repo, cited from the task brief), X292 | C (single source, not this solver) | NO_CH | quantified | the main-anchor reference is reproducible by RANS within about 2%; the in-repo 8-record RANS band (Re_L not equal to the anchor Re) spans -1.8% to +1.0% | band around the reference | not derivable |
| R15 | reference data transcription and configuration label | SP0, CH-SP0 r2, LBM-SUBOFF-BENCH | A (in-repo transcription, four recomputation paths) | CONFIRMED (CH-SP0 reference-area row) | quantified | the anchor value is fixed by the in-repo transcription; the two transcription families differ by about 17% unless the configuration label is applied | none when the AFF-1 label is applied; +16.7% if the AFF-8 value is used by mistake (metric below) | 0 |
| R16 | compute budget feasibility (not an error source) | H8, CH-H8, H3-r2 (throughput record) | A (measured throughput) / B (extrapolation to 7 flow-throughs) | CONFIRMED (CH-H8 C9/C11/C22); REFUTED: 'five flow-throughs are sufficient' (C13) and the fast-batch 0.245 s/step reference (C14) | quantified | 7 flow-throughs of the wall-model runner cost about 0.8 h at L=60 (measured s/step), 0.9 h at L=90 (measured), 2.7 h at L=120 and 43 h at L=240 (16 cores, scaled from the measured L=90 point) | not an error source | not derivable |

## Metrics per row (programmatic)

### R01 solver instability: period-2 (Nyquist) mode - BLOCKING

| metric | value | unit | source | path |
|---|---|---|---|---|
| SP0 S0-A1 C_T (post-warmup CV observer) | 0.0879899 | 1 | `benchmarks/LBM-SUBOFF-BENCH/results.json` | `primary_runs[0].Ct_sim_cv_post_warmup` |
| SP0 S0-A1 relative error | 2700.38 | % | `benchmarks/LBM-SUBOFF-BENCH/results.json` | `primary_runs[0].Ct_sim_cv_post_warmup` |
| H3-r2 runs with period-2 | 7 | runs | `docs/suboff_accuracy/CHH3_analysis.json` | `n_runs (all_period2)` |
| CH-H3 confirmed claims | 6 | claims | `docs/suboff_accuracy/CHH3_claims.json` | `summary.confirmed` |
| SP1 E0b late force-alternation growth rate | 0.0441179 | 1/step | `docs/suboff_accuracy/SP1_data/E0b_L30_base.json` | `series.ct_cv (20-step odd/even envelope, last 4 blocks)` |
| SP1 E1 (channel) Nyquist mode growth rate | 0.0112457 | 1/step | `docs/suboff_accuracy/SP1_data/E1_L30_channel.json` | `analysis.roi_field.ux.blocks.late_growth_rate_per_step` |
| SP1 E1 growth fit R2 | 0.998501 | 1 | `docs/suboff_accuracy/SP1_data/E1_L30_channel.json` | `analysis.roi_field.ux.blocks.late_growth_r2` |
| SP1 E7 (absorbing inlet) Nyquist mode growth rate | -0.00225373 | 1/step | `docs/suboff_accuracy/SP1_data/E7_L30_inlet_sponge.json` | `analysis.roi_field.ux.blocks.late_growth_rate_per_step` |
| SP1 E0 (L=60, 30 steps only) dKE odd/even relative | 4.33307e-05 | 1 | `docs/suboff_accuracy/SP1_data/E0_L60_base.json` | `analysis.series.ke_roi.full_window.odd_even.odd_even_rel` |
| SP1 E2a (nu x3, invalid: fp32 stall) last-block force alternation | -0.00362 | C_T units | `docs/suboff_accuracy/SP1_data/E2a_L30_nu3.json` | `fine_envelopes.ct_cv[-1]` |

Why no magnitude: the C_T mean is not a physical quantity while the mode is present, so no bias relative to the reference can be defined

### R02 statistical estimator: CI95 by flow-through blocks

| metric | value | unit | source | path |
|---|---|---|---|---|
| X107 minimum corrected coverage (n_eff >= 9 cells) | 0.9185 | 1 | `docs/suboff_accuracy/X107_x100_ci95_audit.json` | `summary.oracle_min_corrected_coverage` |
| X112 minimum split-sample coverage | 0.860488 | 1 | `docs/suboff_accuracy/X112_split_sample_ci95.json` | `summary.oracle_min_split_coverage` |
| X112 oracle cells failing the 0.9 coverage gate | 3 | cells | `docs/suboff_accuracy/X112_split_sample_ci95.json` | `summary.oracle_coverage_failure_cells` |

Why no magnitude: the audits are synthetic AR(1) coverage experiments, not SUBOFF force histories; the under-coverage factor on real runs is not measured

### R03 stationarity gate implementation (fail-open history)

| metric | value | unit | source | path |
|---|---|---|---|---|
| X192 mutations replayed | 12 | mutations | `docs/suboff_accuracy/X192_old_gate_cli_replay.json` | `summary.n_mutations` |
| X192 mutations accepted by the old gate | 12 | mutations | `docs/suboff_accuracy/X192_old_gate_cli_replay.json` | `summary.accepted` |

Why no magnitude: a gate defect does not bias C_T; it lets biased runs through

### R04 resolution L / grid convergence

| metric | value | unit | source | path |
|---|---|---|---|---|
| L=120, refinement depth 8, allocated cells | 454719741504 | cells | `docs/suboff_accuracy/CHH1_claims.json` | `claims[C2] (number parsed from the claim text)` |
| H5-r2 |stair - BFL| / BFL at L=60, Re=1000 | 0.19235 | % | `docs/suboff_accuracy/H5R2_fit.json` | `re1e3_fit.points[L=60]` |
| H5-r2 |stair - BFL| / BFL at L=90, Re=1000 | 1.95252 | % | `docs/suboff_accuracy/H5R2_fit.json` | `re1e3_fit.points[L=90]` |
| H5-r2 |stair - BFL| / BFL at L=120, Re=1000 | 0.732299 | % | `docs/suboff_accuracy/H5R2_fit.json` | `re1e3_fit.points[L=120]` |
| L=240 fast-path cells (CH-H8 C9: s/step x MLUPS) | 3.66044e+08 | cells | `docs/suboff_accuracy/CHH8_claims.json` | `claims[C9] (parsed)` |

Why no magnitude: no stationary same-physics L pair exists (period-2), and the only L-dependent numbers (H5-r2) are mesh-source differences at Re=1000, not a grid-convergence study

### R05 wall model / viscosity floor

| metric | value | unit | source | path |
|---|---|---|---|---|
| L=60 nu_floor=1e-3 C_T | 0.0108241 | 1 | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[wm60_re12e6].C_T` |
| L=60 nu_floor=1e-3 relative error | 244.488 | % | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[wm60_re12e6].C_T` |
| L=60 nu_floor=1e-3 CI95 | 0.0241288 | % | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[wm60_re12e6].ci95_pct` |
| L=60 nu_floor=5e-4 C_T | 0.201366 | 1 | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[wm60_re12e6_nf5].C_T` |
| L=60 nu_floor=5e-4 CI95 | 5.19714 | % | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[wm60_re12e6_nf5].ci95_pct` |
| nu_floor / physical wall viscosity at Re=1.2e7 (u_in from case.json) | 3333.33 | 1 | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[wm60_re12e6].nu_floor / (u_in*L/Re)` |

### R06 Mach-number compressibility

| metric | value | unit | source | path |
|---|---|---|---|---|
| Ma=0.05 result files found | 0 | files | `docs/suboff_accuracy/CHH3_analysis.json` | `ma005_files_found` |
| Ma=0.05 jobs timed out | True | bool | `docs/suboff_accuracy/CHH3_analysis.json` | `ma005_timeout` |

Why no magnitude: the C_T(Ma) fit needs at least two stationary Ma points; all measured points are period-2

### R07 viscosity precision (fp32 vs fp64)

| metric | value | unit | source | path |
|---|---|---|---|---|
| main-anchor tau-0.5 at L=60 (X17 delta) | 9.27277e-07 | 1 | `docs/suboff_accuracy/X17_fp32_viscosity_recovery.json` | `amplitude_ladder.anchor_L60.delta` |
| fp32 viscosity error at eps=0.01 | -4.74932 | % | `docs/suboff_accuracy/X17_fp32_viscosity_recovery.json` | `amplitude_ladder.anchor_L60.ladder[eps=0.01].e_fp32` |
| fp32 viscosity error at eps=0.003 | 17.928 | % | `docs/suboff_accuracy/X17_fp32_viscosity_recovery.json` | `amplitude_ladder.anchor_L60.ladder[eps=0.003].e_fp32` |
| fp32 decision at eps=0.001 | FAIL_STALL | label | `docs/suboff_accuracy/X17_fp32_viscosity_recovery.json` | `amplitude_ladder.anchor_L60.ladder[eps=0.001].decision_fp32` |
| H3-r2 fp32 vs fp64 C_T difference (both period-2) | 31.428 | % | `docs/suboff_accuracy/CHH3_analysis.json` | `precision_comparison[re1e6,ma0.1,L90]` |

Why no magnitude: the stalled collision removes the physical viscosity instead of adding a bounded bias, so no single percentage applies; the consequence is that the fp32 runs are not the nominal Reynolds number

### R08 geometry fidelity (voxel staircase vs analytic surface)

| metric | value | unit | source | path |
|---|---|---|---|---|
| block coefficient error, L=60/90/120 (CH-H5 K4) | 2.41437, 2.16373, 2.48954 | % | `docs/suboff_accuracy/CHH5_challenge.md` | `K4 row` |
| voxel wetted area at L=90 | 3510 | lu^2 | `docs/suboff_accuracy/CHH7_challenge.md` | `geometry table` |
| analytic wetted area at L=90 | 2557.68 | lu^2 | `docs/suboff_accuracy/CHH7_challenge.md` | `geometry table` |
| voxel / analytic area | 1.37234 | 1 | `docs/suboff_accuracy/CHH7_challenge.md` | `geometry table (derived)` |

Why no magnitude: the Re=1000 mesh-source deltas cannot be transferred to Re=1.16e7, and the 37% area excess does not translate into a C_T bias without a same-geometry control at the anchor

### R09 force closure: near-cancellation of the momentum-exchange components

| metric | value | unit | source | path |
|---|---|---|---|---|
| cancellation amplification (|F_t|+|F_n|)/|F_total|, nu_floor=1e-3 | 39.4922 | 1 | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[wm60_re12e6].force_means` |
| cancellation amplification, nu_floor=5e-4 | 3.08229 | 1 | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[wm60_re12e6_nf5].force_means` |
| total-force ratio nf1 -> nf5 (H2 interpretation 18.6x) | 18.6035 | 1 | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[*].C_T` |
| tangential-force ratio nf1 -> nf5 | 1.87558 | 1 | `docs/suboff_accuracy/H2_archived_reanalysis.json` | `records[*].force_means.momentum_exchange_tangential_x` |

Why no magnitude: the amplification factor is a sensitivity, not a bias; it converts a 1% tangential-force error into a much larger C_T error only in configurations where the cancellation is large

### R10 domain size, blockage and far-field boundary

| metric | value | unit | source | path |
|---|---|---|---|---|
| blockage beta (grid G1) | 0.116686 | 1 | `benchmarks/LBM-SUBOFF-BENCH/case.json` | `grids.G1.blockage_beta` |
| 1/(1-beta)^2 correction factor | 1.28165 | 1 | `benchmarks/LBM-SUBOFF-BENCH/case.json` | `grids.G1.blockage_beta (derived)` |
| implied raw-vs-corrected difference | -21.9757 | % | `benchmarks/LBM-SUBOFF-BENCH/case.json` | `grids.G1.blockage_beta (derived)` |
| SP1 E0b: x index of the full-domain Nyquist velocity maximum (inlet plane is 0) | 1 | index | `docs/suboff_accuracy/SP1_data/E0b_L30_base.json` | `analysis.full_domain_nyquist.ux.argmax_zyx[2]` |
| SP1 E1 channel: x index of the full-domain Nyquist velocity maximum | 1 | index | `docs/suboff_accuracy/SP1_data/E1_L30_channel.json` | `analysis.full_domain_nyquist.ux.argmax_zyx[2]` |
| SP1 E7 absorbing inlet: x index of the full-domain Nyquist velocity maximum | 40 | index | `docs/suboff_accuracy/SP1_data/E7_L30_inlet_sponge.json` | `analysis.full_domain_nyquist.ux.argmax_zyx[2]` |

### R11 initial field and warm-up

| metric | value | unit | source | path |
|---|---|---|---|---|
| first post-warm-up C_T sample (L=60) | 1.81363 | 1 | `docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json` | `ct_time_series[0].ct_cv` |
| second post-warm-up C_T sample (L=60) | -1.96342 | 1 | `docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json` | `ct_time_series[1].ct_cv` |
| warm-up steps before the first sample | 1500 | steps | `docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json` | `configuration.warmup_steps` |

Why no magnitude: the start-up transient does not bias a stationary average; it only matters through the instability it seeds

### R12 collision kernel: damping of grid-scale modes and ghost-moment rates

| metric | value | unit | source | path |
|---|---|---|---|---|
| MRT non-hydrodynamic rates s_e / s_eps / s_q | s_e=1.19, s_eps=1.4, s_q=1.2 | 1 | `src/tensorlbm/solver3d.py` | `collide_mrt3d defaults` |
| viscous damping nu*k^2, k=pi (1-D Nyquist), L=60 tau | 3.41893e-05 | 1/step | `docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json` | `configuration.collision_nu (derived)` |
| viscous damping 3*nu*k^2 (3-D checkerboard) | 0.000102568 | 1/step | `docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json` | `configuration.collision_nu (derived)` |
| measured growth rate, channel (SP1 E1) | 0.0112457 | 1/step | `docs/suboff_accuracy/SP1_data/E1_L30_channel.json` | `analysis.roi_field.ux.blocks.late_growth_rate_per_step` |
| H7 non-diverged C_T (CH-H7 C06, not usable as evidence of accuracy) | 0.01675 | 1 | `docs/suboff_accuracy/CHH7_challenge.md` | `C06 row` |

Why no magnitude: a damping deficit is not a C_T bias; it is the reason the mode is undamped

### R13 force observer / sampling method

| metric | value | unit | source | path |
|---|---|---|---|---|
| E0b last-block odd/even amplitude, CV observer | -0.0122439 | C_T units | `docs/suboff_accuracy/SP1_data/E0b_L30_base.json` | `series.ct_cv (20-step odd/even envelope, last block)` |
| E0b last-block odd/even amplitude, momentum exchange | -0.00939915 | C_T units | `docs/suboff_accuracy/SP1_data/E0b_L30_base.json` | `series.ct_me (20-step odd/even envelope, last block)` |
| E0 hook vs runner C_T cross-check (L=60, completed run) | 0 | C_T units | `docs/suboff_accuracy/SP1_data/E0_L60_base.json` | `cross_check.max_abs_ct_cv_difference_hook_vs_runner` |

Why no magnitude: the observer does not create the alternation; its sensitivity to grid-scale waves is a separate, unquantified effect

### R14 external solution band (RANS: TensorFVM SST, OpenFOAM)

| metric | value | unit | source | path |
|---|---|---|---|---|
| in-repo RANS band lower edge vs reference | -1.8052 | % | `docs/suboff_accuracy/X292_sp1_reference_band.json` | `rans_band.all.C_T_min (derived)` |
| in-repo RANS band upper edge vs reference | 0.992161 | % | `docs/suboff_accuracy/X292_sp1_reference_band.json` | `rans_band.all.C_T_max (derived)` |
| in-repo RANS records | 8 | records | `docs/suboff_accuracy/X292_sp1_reference_band.json` | `rans_band.all.n_records` |

Why no magnitude: an external band is not an error source of this solver; it bounds what a correct solver should produce. The cross-repo figures in the task brief were not re-verified here.

### R15 reference data transcription and configuration label

| metric | value | unit | source | path |
|---|---|---|---|---|
| main-anchor C_T reference (5.92 kn) | 0.00314207 | 1 | `benchmarks/LBM-SUBOFF-BENCH/results.json` | `reference_recomputation.paths.P1.points['5.92'].CT` |
| main-anchor Reynolds number | 1.16473e+07 | 1 | `benchmarks/LBM-SUBOFF-BENCH/results.json` | `reference_recomputation.paths.P1.points['5.92'].Re` |
| AFF-8 value relative to the AFF-1 anchor (mislabel guard) | 16.7066 | % | `src/tensorlbm/suboff_wallmodel_les_runner.py` | `FULL_HULL_REFERENCE_CT (derived)` |
| analytic wetted area / L^2 (SP0 normalisation) | 0.315765 | 1 | `docs/suboff_accuracy/CHSP0_claims.json` | `S=5.991554684 m2 (0.315764851 L2)` |

### R16 compute budget feasibility (not an error source)

| metric | value | unit | source | path |
|---|---|---|---|---|
| measured s/step, wall-model runner L=90 (16 cores) | 0.146318 | s/step | `docs/suboff_accuracy/H3R2_results/sah3r2_re1e6_ma01.json` | `result.s_per_step` |
| measured s/step, wall-model runner L=60 (16 cores) | 0.213718 | s/step | `docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json` | `result.s_per_step` |
| L=120: 7 flow-throughs wall clock | 9711.21 | s | `docs/suboff_accuracy/H3R2_ma_precision.md` | `§5 (scaled)` |
| L=120: 900 s jobs | 11 | jobs | `docs/suboff_accuracy/H3R2_ma_precision.md` | `§5 (scaled)` |
| L=240: 7 flow-throughs wall clock | 155379 | s | `docs/suboff_accuracy/H3R2_ma_precision.md` | `§5 (scaled)` |
| L=240: 900 s jobs | 173 | jobs | `docs/suboff_accuracy/H3R2_ma_precision.md` | `§5 (scaled)` |
| fast-path L=240 flow-through steps (6 Lf domain) | 24000 | steps | `docs/suboff_accuracy/CHH8_claims.json` | `claims[C9] (derived from the 6 Lf domain)` |
| CH-H8 C22 GPU depth-2 wall clock for 5 flow-throughs | 3.57 | h | `docs/suboff_accuracy/CHH8_claims.json` | `claims[C22] (parsed)` |

Why no magnitude: budget, not bias

## Excluded (refuted or void lanes; not evidence)

- **H6** (REFUTED): lane conclusion void: CH-H6-r2 returned 3 REFUTED / 2 UNVERIFIABLE / 0 CONFIRMED; its stationarity implementation did not follow protocol section 4
- **H7 (6 refuted claims)** (REFUTED (6 of 17)): CH-H7 refuted C02, C05, C10, C13, C15, C16; only the CONFIRMED claims (C01, C03, C06, C07, C08, C09, C12, C14, C17) are quoted above and none is used as accuracy evidence
- **X155 / X169** (NO_CH (X-lane audit: request_changes)): X169 requested changes to the X155 absolute C_T (normalisation bias -28%, 11 of 12 mutations false-accepted); the soft-band epsilon sensitivity is not used
- **X198 / X205** (NO_CH (X-lane audit: REQUEST_CHANGES)): X205 requested changes to the X198 production three-arm result; not used
- **X59** (NO_CH): archive audit verdict FAIL; not used
- **SP1 E2a (nu x3 micro-run)** (n/a (own run)): invalid as a viscosity test: fp32 stalls the collision below tau-0.5 = 3e-3 (X17), so the run did not carry 3x the nominal viscosity

## Wall-model runner budget for 7 flow-throughs (warm-up 2 + sampling 5)

| L | cells | s/step | flow-through steps | total steps | wall clock s | 900 s jobs |
|---|---|---|---|---|---|---|
| 60 | 4.32e+05 | 0.2137 | 2000 | 14000 | 2992 | 4 |
| 90 | 1.458e+06 | 0.1463 | 3000 | 21000 | 3073 | 4 |
| 120 | 3.456e+06 | 0.3468 | 4000 | 28000 | 9711 | 11 |
| 240 | 2.765e+07 | 2.775 | 8000 | 56000 | 155379 | 173 |

