# Repository tracked-file hygiene audit

- Schema version: 1
- Tracked entries: 22618
- Unique tracked paths: 22618
- Large tracked files: 2
- Tracked paths matching ignore rules: 247
- Nested checkout signatures: 2
- Snapshot-style tracked paths: 8
- Total findings: 259
- Verdict: FAIL

## Findings

| Kind | Path | Detail |
|---|---|---|
| large_tracked | `docs/assets/static-cut-cell-bgk/shear-64.json.gz` | tracked file meets or exceeds the configured size threshold (6313776 bytes >= 5242880 bytes) |
| large_tracked | `models/suboff_v0.3.pt` | tracked file meets or exceeds the configured size threshold (15901363 bytes >= 5242880 bytes) |
| nested_checkout | `development/archived/mission_workspaces/m29173/work/mm_stage` | tracked pyproject/src signature indicates a nested checkout snapshot |
| nested_checkout | `development/legacy/TensorLBM` | tracked pyproject/src signature indicates a nested checkout snapshot |
| snapshot_path | `development/audit/m21594/snapshot/artifacts/xval_two_component_sc_layered_poiseuille_edm/quick_validation_results.json` | tracked path is a snapshot/checkpoint-style artifact |
| snapshot_path | `development/audit/m21594/snapshot/docs/XVAL-LBM-TWO-COMPONENT-SC-LAYERED-POISEUILLE-EDM-STATUS.md` | tracked path is a snapshot/checkpoint-style artifact |
| snapshot_path | `development/audit/m21594/snapshot/docs/XVAL-LBM-TWO-COMPONENT-SC-LAYERED-POISEUILLE-EDM.md` | tracked path is a snapshot/checkpoint-style artifact |
| snapshot_path | `development/audit/m21594/snapshot/run_quick_validation.py` | tracked path is a snapshot/checkpoint-style artifact |
| snapshot_path | `development/audit/m21594/snapshot/src/tensorlbm/verification/layered_poiseuille/analytic.py` | tracked path is a snapshot/checkpoint-style artifact |
| snapshot_path | `development/audit/m21594/snapshot/src/tensorlbm/verification/layered_poiseuille/run_two_component_sc_validation.py` | tracked path is a snapshot/checkpoint-style artifact |
| snapshot_path | `development/audit/m21594/snapshot/src/tensorlbm/verification/layered_poiseuille/two_component_sc.py` | tracked path is a snapshot/checkpoint-style artifact |
| snapshot_path | `development/audit/m21594/snapshot/tests/test_two_component_sc_layered_poiseuille.py` | tracked path is a snapshot/checkpoint-style artifact |
| tracked_ignored | `benchmarks/LBM-SC-MCMP-PSI-FIELD/diag_r2.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/miz_coupling/results/acceptance.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R1_plate200_bgk_tau053.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R1p_plate200_bgk_tau053.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R2_plate200_trt_lam3_16.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R2p_plate200_trt_lam3_16.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R3_plate400_trt_lam3_16.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R3p_plate400_trt_lam3_16.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R4_plate400_bgk_tau053.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R4p_plate400_bgk_tau053.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R5p_plate400_y1600_bgk.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/results/R6p_plate400_y1600_trt.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/A.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/A_mid_zouhe.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/B.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/B_mid_conv.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/C.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/C_bot_conv.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/D.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/D_bot_zouhe.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/M1.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/M1_mid_hires.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/M2.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/M2_bot_hires.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/S1.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/S1_bot_zouhe.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/S2.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/S2_bot_conv.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/S3.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/S3_mid_zouhe.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/blasius_flat_plate/runs/diag.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/channel_turb_3d/runs/128x32/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/channel_turb_3d/runs/128x32/run_metadata.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/channel_turb_3d/runs/128x32/velocity_profile.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/channel_turb_3d/runs/256x64/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/channel_turb_3d/runs/256x64/run_metadata.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/channel_turb_3d/runs/256x64/velocity_profile.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/cylinder_re40_st/w11/diag/floor_20261008/diag_floor.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/cylinder_re40_st/w11/src/diag_domain.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/cylinder_re40_st/w11/src/diag_geom.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/cylinder_re40_st/w11/src/diag_geom_report.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/ext_f_ny256_arm0.95.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/ext_f_ny256_arm1.05.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm0.85.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm0.95.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm1.0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm1.05.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm1.15.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm1.3.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm0.85.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm0.95.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm1.0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm1.05.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm1.15.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm1.3.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm0.85.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm0.95.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm1.0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm1.05.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm1.15.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm1.3.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2fp64_ny64_arm0.85.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2fp64_ny64_arm0.95.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2fp64_ny64_arm1.05.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2fp64_ny64_arm1.15.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny128_arm0.95.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny128_arm1.3.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm0.85.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm0.95.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm1.05.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm1.15.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm1.3.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/beta_compare.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/beta_curve.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/beta_curve.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/beta_eulerian.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/history.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/ice_profile.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/ice_shape.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/icing_metrics.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/beta_compare.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/beta_curve.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/beta_curve.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/beta_eulerian.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/history.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/ice_profile.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/ice_shape.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/icing_metrics.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/beta_compare.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/beta_curve.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/beta_curve.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/beta_eulerian.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/history.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/ice_profile.csv` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/ice_shape.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/icing_metrics.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/archived/historical_runs/fs_aprime_20260929/runs/fs_aprime_20260929/aprime_iso_g0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/archived/historical_runs/fs_aprime_20260929/runs/fs_aprime_20260929/aprime_n3_g0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/archived/historical_runs/fs_aprime_20260929/runs/fs_aprime_20260929/legacy_g0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/diagnose_naca.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/diagnose_stl_normals.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/diagnose_stl_normals2.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/diagnose_stl_normals3.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/diagnose_stl_normals4.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/diagnose_stl_normals5.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/diagnose_stl_normals6.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/naca_bfl_wall_me_test.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/naca_chord400_4card.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/naca_grid_conv_worker.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/experiments/archived/naca_large_domain_worker.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/diag_acoustic.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/diag_beta.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/diag_cheap_acoustic.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/diag_phase.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/diag_spinup.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/diag_windows.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/beta00025.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/beta00050.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/beta00100.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/beta00200.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/beta00400.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/kc0.05.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/kc0.10.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/kc0.20.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/kc0.40.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/kc1.00.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/shipped_kc10.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/spin01.5.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/spin05.0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/spin10.0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/spin20.0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/addedmass_kc_response_envelope/runs/spin30.0.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/benchmark_method_selection/runs/A1_D10/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/benchmark_method_selection/runs/A1_D10/trace.npz` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/benchmark_method_selection/runs/A2_D10/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/benchmark_method_selection/runs/A2_D10/trace.npz` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/benchmark_method_selection/runs/A3_D10/fail.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/benchmark_method_selection/runs/A4_D10/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/benchmark_method_selection/runs/A4_D10/trace.npz` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/benchmark_method_selection/runs/A5_D10/fail.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2_b50_d16/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2l_b100_d16/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2l_b25_d16/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2l_b50_d16_int4/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2l_b50_d16_kc_half/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/runs/e3_beta_50/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/runs/manifest.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/runs/proto_t1p5_m3/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/runs/proto_t3_m3/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/runs/proto_t8_m5/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/runs/rep_d12/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/runs/rep_d16/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/mass_analogue_inventory_rounds/runs/rep_d8/result.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_bfl_tau_chain.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_costheta_steady.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_cv_components.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_geo_r6_r8.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_ghost_outer_feed.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_ghost_sign.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_mem_links.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_momentum_audit.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_octree_freeze.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_octree_step.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_qfield_r6_r8.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_r6_r8_geometry.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_r6_r8_geometry2.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_r8_r6_deep.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_reflux_probe.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_shell_rings.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/octree-sphere-diagnostics/diag_stale_tensor.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_closure_bench.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_collapse_test.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_entry_diagnosis.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_entry_fix.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_eos_cg_ok.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_eos_coupling.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_gas_relax.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_gf_wallbc.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_mh_bubble.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_phi_fix_eos.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_piston.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_piston_ok.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_piston_profile.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_piston_pv.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_verify3.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_wallbc_round2.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/SUMMARY_why_no_compress.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/bench_hydro.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/bench_hydro.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/bench_laplace.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/bench_laplace.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/closure_bench.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/closure_bench.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/cloud.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/cloud_early.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/collapse.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/collapse.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/curves.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/dambreak_120.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/dambreak_120.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/dambreak_nx120_frames.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/droplet.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/droplet_frames.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/entry_bench.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/entry_bench2.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/entry_cloud.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/entry_cloud2.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/entry_gas.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/entry_gas2.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/laplace.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/laplace_check.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/pg2_nx12_U060.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/pg2_nx6_U030.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/pg2_nx6_U060.log` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/piston.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/piston_cloud.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/piston_cloud.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/piston_gf.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/piston_gf_nx12_U0.060.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/piston_gf_nx6_U0.030.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/piston_gf_nx6_U0.060.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/refactor_regression.png` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/slam1d.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/slam_slam.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/phase-field-entry/results/summary.txt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_edm_R10.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_edm_R14.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_edm_R18.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_guo_R10.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_guo_R14.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_guo_R18.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_edm_R10.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_edm_R14.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_edm_R18.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_guo_R10.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_guo_R14.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_guo_R18.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/pluggable-scmp-forcing/m29856/runs/results.json` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/propeller-geometry-diagnostic/diag_propeller_mask.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/thermal-d12-repair/diag_dhc_spinup.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/thermal-d12-repair/diag_rb_spinup.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `development/verification/thermal-d12-repair/diag_thermal_invariance.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `models/suboff_v0.3.pt` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `scripts/diag_ghost_hosts.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `scripts/diag_l1_outer_bc.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `scripts/diag_nearwall_iface.py` | tracked path matches an ignore rule; ignore rules do not untrack it |
| tracked_ignored | `tests/diagnose_q.py` | tracked path matches an ignore rule; ignore rules do not untrack it |

## Interpretation

Ignore rules affect untracked paths only. A tracked path that matches an ignore rule remains in the index and in repository history. Large tracked files and nested checkout signatures therefore require explicit review, allowlisting, or removal in a separate change.
