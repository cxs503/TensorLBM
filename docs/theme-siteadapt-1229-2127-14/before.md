# Docker build-context hygiene audit

- Schema version: 1
- Total entries: 22960
- Included entries: 22934
- Excluded entries: 26
- Included bytes: 631490390
- Excluded bytes: 74510
- Large files: 0
- Heavy binaries: 494
- Snapshot paths: 8
- Run artifacts: 522
- Total findings: 1024
- Verdict: FAIL

## Findings

| Kind | Path | Detail |
|---|---|---|
| heavy_binary | `benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/out/dhc_ra1e5_N128.npz` | included file has a heavy binary or archive suffix (525990 bytes) |
| heavy_binary | `benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/out/dhc_ra1e5_N64.npz` | included file has a heavy binary or archive suffix (132774 bytes) |
| heavy_binary | `benchmarks/LBM-DHC-RA1E5-PR071-UMAX/out/dhc_ra1e5_umax_N128.npz` | included file has a heavy binary or archive suffix (525990 bytes) |
| heavy_binary | `benchmarks/LBM-DHC-RA1E5-PR071-UMAX/out/dhc_ra1e5_umax_N64.npz` | included file has a heavy binary or archive suffix (132774 bytes) |
| heavy_binary | `benchmarks/LBM-MCMP-POISEUILLE-M5/hard_qw38/profiles.npz` | included file has a heavy binary or archive suffix (193490 bytes) |
| heavy_binary | `benchmarks/LBM-MCMP-POISEUILLE-M5/hard_qw38/profiles_M0.5.npz` | included file has a heavy binary or archive suffix (129002 bytes) |
| heavy_binary | `benchmarks/LBM-MCMP-POISEUILLE-M5/hard_qw38/profiles_M1.npz` | included file has a heavy binary or archive suffix (129002 bytes) |
| heavy_binary | `benchmarks/LBM-MCMP-POISEUILLE-M5/hard_qw38/profiles_M5.npz` | included file has a heavy binary or archive suffix (129002 bytes) |
| heavy_binary | `benchmarks/LBM-POISSON-MMS-2D/fields.npz` | included file has a heavy binary or archive suffix (631089 bytes) |
| heavy_binary | `benchmarks/LBM-PYLBM-H5-CAVITY-ARM-B/field_3000.npz` | included file has a heavy binary or archive suffix (47229 bytes) |
| heavy_binary | `benchmarks/LBM-SPHERE-DRAG-SN-R3/velocity_slice_midy.npz` | included file has a heavy binary or archive suffix (1302203 bytes) |
| heavy_binary | `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/series.npz` | included file has a heavy binary or archive suffix (267418 bytes) |
| heavy_binary | `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/series_r2.npz` | included file has a heavy binary or archive suffix (267519 bytes) |
| heavy_binary | `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/series_sensitivity_D10.npz` | included file has a heavy binary or archive suffix (336323 bytes) |
| heavy_binary | `benchmarks/case_pool/backward_step_armaly/evidence/cli_re100_m16/field.npz` | included file has a heavy binary or archive suffix (49403 bytes) |
| heavy_binary | `benchmarks/case_pool/mcmp_laplace/artifacts/hero_fields.npz` | included file has a heavy binary or archive suffix (110738 bytes) |
| heavy_binary | `benchmarks/case_pool/rayleigh_taylor_atwood05/artifacts/fields/fields_A050_l064_g2e-4.npz` | included file has a heavy binary or archive suffix (497823 bytes) |
| heavy_binary | `benchmarks/case_pool/taylor_green_3d/artifacts/field_primary.npz` | included file has a heavy binary or archive suffix (32691 bytes) |
| heavy_binary | `benchmarks/cross_validation/cavity_cpu_baseline_reference/evidence/m29177/run/lid_driven_cavity/nx33_re100_uin0.100_steps300/reference_block.npz` | included file has a heavy binary or archive suffix (29380 bytes) |
| heavy_binary | `benchmarks/cross_validation/cavity_cpu_baseline_reference/evidence/m29402/run/lid_driven_cavity/nx33_re100_uin0.100_steps300/reference_block.npz` | included file has a heavy binary or archive suffix (29380 bytes) |
| heavy_binary | `benchmarks/cross_validation/mcmp_verification_calibration/replays/2026-12-29-15fd447b/hero_fields.npz` | included file has a heavy binary or archive suffix (108693 bytes) |
| heavy_binary | `benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/verify_r1/artifacts/field_profiles_r1.npz` | included file has a heavy binary or archive suffix (71934 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/A_30.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/A_60.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/A_90.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/B_120.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/B_150.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/B_30.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/B_60.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/B_90.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/CAL_0.15.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/CAL_0.3.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/CAL_0.45.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/CAL_0.6.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/CAL_0.75.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/CAL_0.9.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/lbm-shan-chen-contact-angle/stages/CAL_0.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b5/b5_s3000_d1200_beta.npz` | included file has a heavy binary or archive suffix (1856 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b5/b5_s3000_d120_beta.npz` | included file has a heavy binary or archive suffix (1857 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b5/b5_s3000_d240_beta.npz` | included file has a heavy binary or archive suffix (1854 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b5/b5_s3000_d300_beta.npz` | included file has a heavy binary or archive suffix (1861 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b5/b5_s3000_d600_beta.npz` | included file has a heavy binary or archive suffix (1855 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b5/b5_s6000_d240_beta.npz` | included file has a heavy binary or archive suffix (1869 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b5/b5_s800_d240_beta.npz` | included file has a heavy binary or archive suffix (1827 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b6/b6_nx320_beta.npz` | included file has a heavy binary or archive suffix (1644 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b6/b6_nx480_beta.npz` | included file has a heavy binary or archive suffix (2380 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b6/b6_nx640_beta.npz` | included file has a heavy binary or archive suffix (2711 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b7/b3_c31_glaze_fields.npz` | included file has a heavy binary or archive suffix (627886 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b7/b3_c32_mixed_fields.npz` | included file has a heavy binary or archive suffix (627319 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/evidence/b7/b3_c33_rime_fields.npz` | included file has a heavy binary or archive suffix (627346 bytes) |
| heavy_binary | `benchmarks/pending/aircraft_icing_rg15_ipw2/reference/RG-15_c0.3_tgap2mm.dat` | included file has a heavy binary or archive suffix (8647 bytes) |
| heavy_binary | `benchmarks/pending/capillary_invasion_washburn/out_part2_W128_final.npz` | included file has a heavy binary or archive suffix (165609 bytes) |
| heavy_binary | `benchmarks/pending/capillary_invasion_washburn/out_part2_W32_final.npz` | included file has a heavy binary or archive suffix (62378 bytes) |
| heavy_binary | `benchmarks/pending/capillary_invasion_washburn/out_part2_W64_final.npz` | included file has a heavy binary or archive suffix (104102 bytes) |
| heavy_binary | `benchmarks/pending/dam_break_mm_channel/crosscheck/observations.zip` | included file has a heavy binary or archive suffix (649750 bytes) |
| heavy_binary | `benchmarks/pending/dam_break_mm_channel/histories.zip` | included file has a heavy binary or archive suffix (667674 bytes) |
| heavy_binary | `benchmarks/pending/dit_turbulence/cs_scan_20260820/data_N128_cs013.npz` | included file has a heavy binary or archive suffix (73718 bytes) |
| heavy_binary | `benchmarks/pending/dit_turbulence/cs_scan_20260820/data_N128_cs014.npz` | included file has a heavy binary or archive suffix (73718 bytes) |
| heavy_binary | `benchmarks/pending/dit_turbulence/cs_scan_20260820/data_N256_cs013.npz` | included file has a heavy binary or archive suffix (140762 bytes) |
| heavy_binary | `benchmarks/pending/dit_turbulence/data_N128.npz` | included file has a heavy binary or archive suffix (73718 bytes) |
| heavy_binary | `benchmarks/pending/dit_turbulence/data_N256.npz` | included file has a heavy binary or archive suffix (140762 bytes) |
| heavy_binary | `benchmarks/pending/dit_turbulence/data_N64.npz` | included file has a heavy binary or archive suffix (39894 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop10/slice_00000000.npz` | included file has a heavy binary or archive suffix (14666 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop10/slice_00000300.npz` | included file has a heavy binary or archive suffix (21904 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop10/volume_00000000.npz` | included file has a heavy binary or archive suffix (17332 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop10/volume_00000300.npz` | included file has a heavy binary or archive suffix (104725 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop6/slice_00000000.npz` | included file has a heavy binary or archive suffix (8568 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop6/slice_00000300.npz` | included file has a heavy binary or archive suffix (12995 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop6/volume_00000000.npz` | included file has a heavy binary or archive suffix (6171 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop6/volume_00000300.npz` | included file has a heavy binary or archive suffix (46800 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop8/slice_00000000.npz` | included file has a heavy binary or archive suffix (11512 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop8/slice_00000300.npz` | included file has a heavy binary or archive suffix (17233 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop8/volume_00000000.npz` | included file has a heavy binary or archive suffix (10279 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32-droplets/drop8/volume_00000300.npz` | included file has a heavy binary or archive suffix (74126 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/flat/slice_00000000.npz` | included file has a heavy binary or archive suffix (1558 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/flat/slice_00000300.npz` | included file has a heavy binary or archive suffix (2169 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/flat/volume_00000000.npz` | included file has a heavy binary or archive suffix (1012 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/flat/volume_00000300.npz` | included file has a heavy binary or archive suffix (1120 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear100/slice_00000000.npz` | included file has a heavy binary or archive suffix (8722 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear100/slice_00000300.npz` | included file has a heavy binary or archive suffix (16943 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear100/slice_00000600.npz` | included file has a heavy binary or archive suffix (17119 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear100/volume_00000000.npz` | included file has a heavy binary or archive suffix (8073 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear100/volume_00000300.npz` | included file has a heavy binary or archive suffix (31967 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear100/volume_00000600.npz` | included file has a heavy binary or archive suffix (33592 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear5000dsm/slice_00000000.npz` | included file has a heavy binary or archive suffix (8722 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear5000dsm/slice_00000300.npz` | included file has a heavy binary or archive suffix (17219 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear5000dsm/slice_00000600.npz` | included file has a heavy binary or archive suffix (17519 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear5000dsm/volume_00000000.npz` | included file has a heavy binary or archive suffix (8073 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear5000dsm/volume_00000300.npz` | included file has a heavy binary or archive suffix (32501 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear5000dsm/volume_00000600.npz` | included file has a heavy binary or archive suffix (34539 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear500g0/slice_00000000.npz` | included file has a heavy binary or archive suffix (8710 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear500g0/slice_00000300.npz` | included file has a heavy binary or archive suffix (15432 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear500g0/slice_00000600.npz` | included file has a heavy binary or archive suffix (15453 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear500g0/volume_00000000.npz` | included file has a heavy binary or archive suffix (8073 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear500g0/volume_00000300.npz` | included file has a heavy binary or archive suffix (30848 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/linear500g0/volume_00000600.npz` | included file has a heavy binary or archive suffix (31400 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/mrt5000_b.05/slice_00000000.npz` | included file has a heavy binary or archive suffix (8722 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/mrt5000_b.05/slice_00000300.npz` | included file has a heavy binary or archive suffix (18872 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/mrt5000_b.05/volume_00000000.npz` | included file has a heavy binary or archive suffix (8073 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/mrt5000_b.05/volume_00000300.npz` | included file has a heavy binary or archive suffix (39103 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/stable/slice_00000000.npz` | included file has a heavy binary or archive suffix (1958 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/stable/slice_00000300.npz` | included file has a heavy binary or archive suffix (2411 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/stable/volume_00000000.npz` | included file has a heavy binary or archive suffix (1011 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0-fp32/stable/volume_00000300.npz` | included file has a heavy binary or archive suffix (1122 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop10/slice_00000000.npz` | included file has a heavy binary or archive suffix (24350 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop10/slice_00000300.npz` | included file has a heavy binary or archive suffix (46096 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop10/volume_00000000.npz` | included file has a heavy binary or archive suffix (29604 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop10/volume_00000300.npz` | included file has a heavy binary or archive suffix (232407 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop6/slice_00000000.npz` | included file has a heavy binary or archive suffix (14186 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop6/slice_00000300.npz` | included file has a heavy binary or archive suffix (26822 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop6/volume_00000000.npz` | included file has a heavy binary or archive suffix (10342 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop6/volume_00000300.npz` | included file has a heavy binary or archive suffix (100982 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop8/slice_00000000.npz` | included file has a heavy binary or archive suffix (18916 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop8/slice_00000300.npz` | included file has a heavy binary or archive suffix (35385 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop8/volume_00000000.npz` | included file has a heavy binary or archive suffix (17815 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/drop8/volume_00000300.npz` | included file has a heavy binary or archive suffix (156273 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/flat/slice_00000000.npz` | included file has a heavy binary or archive suffix (3600 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/flat/slice_00000300.npz` | included file has a heavy binary or archive suffix (4238 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/flat/volume_00000000.npz` | included file has a heavy binary or archive suffix (1392 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/flat/volume_00000300.npz` | included file has a heavy binary or archive suffix (1459 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear100/slice_00000000.npz` | included file has a heavy binary or archive suffix (25678 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear100/slice_00000300.npz` | included file has a heavy binary or archive suffix (29950 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear100/slice_00000600.npz` | included file has a heavy binary or archive suffix (33838 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear100/volume_00000000.npz` | included file has a heavy binary or archive suffix (20325 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear100/volume_00000300.npz` | included file has a heavy binary or archive suffix (43830 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear100/volume_00000600.npz` | included file has a heavy binary or archive suffix (67260 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear5000dsm/slice_00000000.npz` | included file has a heavy binary or archive suffix (25678 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear5000dsm/slice_00000300.npz` | included file has a heavy binary or archive suffix (30161 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear5000dsm/slice_00000600.npz` | included file has a heavy binary or archive suffix (33839 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear5000dsm/volume_00000000.npz` | included file has a heavy binary or archive suffix (20325 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear5000dsm/volume_00000300.npz` | included file has a heavy binary or archive suffix (43705 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear5000dsm/volume_00000600.npz` | included file has a heavy binary or archive suffix (69716 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear500g0/slice_00000000.npz` | included file has a heavy binary or archive suffix (25054 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear500g0/slice_00000300.npz` | included file has a heavy binary or archive suffix (30209 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear500g0/slice_00000600.npz` | included file has a heavy binary or archive suffix (30216 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear500g0/volume_00000000.npz` | included file has a heavy binary or archive suffix (20325 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear500g0/volume_00000300.npz` | included file has a heavy binary or archive suffix (44136 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/linear500g0/volume_00000600.npz` | included file has a heavy binary or archive suffix (44288 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/mrt5000_b.05/slice_00000000.npz` | included file has a heavy binary or archive suffix (25678 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/mrt5000_b.05/slice_00000300.npz` | included file has a heavy binary or archive suffix (33076 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/mrt5000_b.05/slice_00000600.npz` | included file has a heavy binary or archive suffix (38822 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/mrt5000_b.05/volume_00000000.npz` | included file has a heavy binary or archive suffix (20325 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/mrt5000_b.05/volume_00000300.npz` | included file has a heavy binary or archive suffix (52831 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/mrt5000_b.05/volume_00000600.npz` | included file has a heavy binary or archive suffix (84742 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/stable/slice_00000000.npz` | included file has a heavy binary or archive suffix (4262 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/stable/slice_00000300.npz` | included file has a heavy binary or archive suffix (4425 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/stable/volume_00000000.npz` | included file has a heavy binary or archive suffix (1377 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/g0/stable/volume_00000300.npz` | included file has a heavy binary or archive suffix (1463 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/slice_00000000.npz` | included file has a heavy binary or archive suffix (60125 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/slice_00000240.npz` | included file has a heavy binary or archive suffix (121042 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/slice_00000480.npz` | included file has a heavy binary or archive suffix (122797 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/slice_00000720.npz` | included file has a heavy binary or archive suffix (137386 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/slice_00000960.npz` | included file has a heavy binary or archive suffix (143153 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/slice_00001200.npz` | included file has a heavy binary or archive suffix (144545 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/volume_00000000.npz` | included file has a heavy binary or archive suffix (32548 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/volume_00000240.npz` | included file has a heavy binary or archive suffix (84675 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/volume_00000480.npz` | included file has a heavy binary or archive suffix (87174 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/volume_00000720.npz` | included file has a heavy binary or archive suffix (92472 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/volume_00000960.npz` | included file has a heavy binary or archive suffix (94258 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl16/volume_00001200.npz` | included file has a heavy binary or archive suffix (95456 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/slice_00000000.npz` | included file has a heavy binary or archive suffix (94565 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/slice_00000375.npz` | included file has a heavy binary or archive suffix (316967 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/slice_00000750.npz` | included file has a heavy binary or archive suffix (329623 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/slice_00001125.npz` | included file has a heavy binary or archive suffix (336859 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/slice_00001500.npz` | included file has a heavy binary or archive suffix (344956 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/slice_00001875.npz` | included file has a heavy binary or archive suffix (350277 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/volume_00000000.npz` | included file has a heavy binary or archive suffix (79134 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/volume_00000375.npz` | included file has a heavy binary or archive suffix (349236 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/volume_00000750.npz` | included file has a heavy binary or archive suffix (351843 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/volume_00001125.npz` | included file has a heavy binary or archive suffix (355222 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/volume_00001500.npz` | included file has a heavy binary or archive suffix (359383 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/receipts/g1-nl25/volume_00001875.npz` | included file has a heavy binary or archive suffix (363928 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/p1/linear5000dsm/slice_00000000.npz` | included file has a heavy binary or archive suffix (25670 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/p1/linear5000dsm/slice_00000300.npz` | included file has a heavy binary or archive suffix (30259 bytes) |
| heavy_binary | `benchmarks/pending/rti3d_yin2026/evidence/p1/linear5000dsm/slice_00000600.npz` | included file has a heavy binary or archive suffix (33850 bytes) |
| heavy_binary | `benchmarks/verified/cavity/re3200/out/re3200_n128_fields.npz` | included file has a heavy binary or archive suffix (118146 bytes) |
| heavy_binary | `benchmarks/verified/cavity_3d_full/case_643.npz` | included file has a heavy binary or archive suffix (2785069 bytes) |
| heavy_binary | `benchmarks/verified/compressible_shock_family/out/fields/dmr_240x60.npz` | included file has a heavy binary or archive suffix (110362 bytes) |
| heavy_binary | `benchmarks/verified/compressible_shock_family/out/fields/dmr_360x90.npz` | included file has a heavy binary or archive suffix (227467 bytes) |
| heavy_binary | `benchmarks/verified/compressible_shock_family/out/fields/dmr_480x120.npz` | included file has a heavy binary or archive suffix (382199 bytes) |
| heavy_binary | `benchmarks/verified/compressible_shock_family/out/fields/ffs_150x50.npz` | included file has a heavy binary or archive suffix (99028 bytes) |
| heavy_binary | `benchmarks/verified/compressible_shock_family/out/fields/ffs_225x75.npz` | included file has a heavy binary or archive suffix (215214 bytes) |
| heavy_binary | `benchmarks/verified/compressible_shock_family/out/fields/ffs_300x100.npz` | included file has a heavy binary or archive suffix (376478 bytes) |
| heavy_binary | `benchmarks/verified/cylinder/re100_dfg/artifacts/level_D20_u0600.series.npz` | included file has a heavy binary or archive suffix (170760 bytes) |
| heavy_binary | `benchmarks/verified/cylinder/re100_dfg/artifacts/level_D20_u0833.series.npz` | included file has a heavy binary or archive suffix (170760 bytes) |
| heavy_binary | `benchmarks/verified/cylinder/re100_dfg/artifacts/level_D28_u0833.series.npz` | included file has a heavy binary or archive suffix (243464 bytes) |
| heavy_binary | `benchmarks/verified/cylinder/re100_dfg/artifacts/level_D40_u0833.series.npz` | included file has a heavy binary or archive suffix (330920 bytes) |
| heavy_binary | `benchmarks/verified/kovasznay_2d/reproduction/evidence/2026-12-06-4f8714d2/field_ny64.npz` | included file has a heavy binary or archive suffix (312297 bytes) |
| heavy_binary | `benchmarks/verified/permeability3d/figures/case_phi0.343_N64_fs10.npz` | included file has a heavy binary or archive suffix (10014 bytes) |
| heavy_binary | `benchmarks/verified/poiseuille_3d_annulus/case_Ro20_field.npz` | included file has a heavy binary or archive suffix (14247 bytes) |
| heavy_binary | `benchmarks/verified/rotating_duct_frame_w2/records/rotating_duct_frame_w2_fields.npz` | included file has a heavy binary or archive suffix (102741 bytes) |
| heavy_binary | `benchmarks/verified/rotating_w3/records/rotating_w3_fields.npz` | included file has a heavy binary or archive suffix (29864 bytes) |
| heavy_binary | `benchmarks/verified/sod_shock_tube/profiles_nx2000.npz` | included file has a heavy binary or archive suffix (18604 bytes) |
| heavy_binary | `benchmarks/verified/sod_shock_tube/profiles_nx4000.npz` | included file has a heavy binary or archive suffix (31801 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_0.50050_N96.npz` | included file has a heavy binary or archive suffix (4302 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_0.5050_N96.npz` | included file has a heavy binary or archive suffix (4310 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_0.5100_N96.npz` | included file has a heavy binary or archive suffix (4325 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_0.5150_N96.npz` | included file has a heavy binary or archive suffix (4301 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_0.5200_N96.npz` | included file has a heavy binary or archive suffix (4293 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5005_N144.npz` | included file has a heavy binary or archive suffix (4310 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5005_N96.npz` | included file has a heavy binary or archive suffix (4301 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5050_N144.npz` | included file has a heavy binary or archive suffix (4315 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5050_N96.npz` | included file has a heavy binary or archive suffix (4307 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5100_N144.npz` | included file has a heavy binary or archive suffix (4329 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5100_N96.npz` | included file has a heavy binary or archive suffix (4332 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5150_N144.npz` | included file has a heavy binary or archive suffix (4318 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5150_N96.npz` | included file has a heavy binary or archive suffix (4298 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5200_N144.npz` | included file has a heavy binary or archive suffix (4306 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5200_N96.npz` | included file has a heavy binary or archive suffix (4306 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5300_N144.npz` | included file has a heavy binary or archive suffix (4308 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw/case_tau0.5300_N96.npz` | included file has a heavy binary or archive suffix (4302 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_calib/case_calibN48_tau0.5100_s800.npz` | included file has a heavy binary or archive suffix (6240 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5005_N32.npz` | included file has a heavy binary or archive suffix (4290 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5005_N48.npz` | included file has a heavy binary or archive suffix (4292 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5050_N32.npz` | included file has a heavy binary or archive suffix (4310 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5050_N48.npz` | included file has a heavy binary or archive suffix (4301 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5100_N32.npz` | included file has a heavy binary or archive suffix (4295 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5100_N48.npz` | included file has a heavy binary or archive suffix (4295 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5150_N32.npz` | included file has a heavy binary or archive suffix (4290 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5150_N48.npz` | included file has a heavy binary or archive suffix (4300 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5200_N32.npz` | included file has a heavy binary or archive suffix (4292 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5200_N48.npz` | included file has a heavy binary or archive suffix (4298 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5300_N32.npz` | included file has a heavy binary or archive suffix (4287 bytes) |
| heavy_binary | `benchmarks/verified/suboff_tau_grid_w22/raw_pilot/case_tau0.5300_N48.npz` | included file has a heavy binary or archive suffix (4296 bytes) |
| heavy_binary | `benchmarks/xval_akai2018_wetting/_last_phi_ctl60.npy` | included file has a heavy binary or archive suffix (49280 bytes) |
| heavy_binary | `benchmarks/xval_akai2018_wetting/_last_phi_gk30.npy` | included file has a heavy binary or archive suffix (49280 bytes) |
| heavy_binary | `benchmarks/xval_akai2018_wetting/_last_phi_gk60.npy` | included file has a heavy binary or archive suffix (49280 bytes) |
| heavy_binary | `benchmarks/xval_akai2018_wetting/_last_phi_gk90.npy` | included file has a heavy binary or archive suffix (49280 bytes) |
| heavy_binary | `benchmarks/xval_akai2018_wetting_rotation/_smoke/out_rot_60/phi_final.npy` | included file has a heavy binary or archive suffix (98432 bytes) |
| heavy_binary | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_snapshot_fw05241.npy` | included file has a heavy binary or archive suffix (32896 bytes) |
| heavy_binary | `benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_solid_fw05241.npy` | included file has a heavy binary or archive suffix (8320 bytes) |
| heavy_binary | `benchmarks/xval_openlbmpm_wetting/phi_cot60.npy` | included file has a heavy binary or archive suffix (49280 bytes) |
| heavy_binary | `benchmarks/xval_openlbmpm_wetting/phi_ctl60.npy` | included file has a heavy binary or archive suffix (49280 bytes) |
| heavy_binary | `benchmarks/xval_peskin_stencil_mdf_r2/artifacts/field_peskin4pt_it5_D8_box5.npz` | included file has a heavy binary or archive suffix (20456 bytes) |
| heavy_binary | `benchmarks/xval_peskin_stencil_mdf_r2/artifacts/field_peskin4pt_it5_D8_box6.npz` | included file has a heavy binary or archive suffix (28904 bytes) |
| heavy_binary | `development/archived/mission_workspaces/cj12454/repo/benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/out/dhc_ra1e5_N128.npz` | included file has a heavy binary or archive suffix (525990 bytes) |
| heavy_binary | `development/archived/mission_workspaces/cj12454/repo/benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/out/dhc_ra1e5_N64.npz` | included file has a heavy binary or archive suffix (132774 bytes) |
| heavy_binary | `development/archived/mission_workspaces/cj12454/repo/benchmarks/case_pool/backward_step_armaly/evidence/cli_re100_m16/field.npz` | included file has a heavy binary or archive suffix (49403 bytes) |
| heavy_binary | `development/archived/mission_workspaces/cj12454/repo/benchmarks/case_pool/mcmp_laplace/artifacts/hero_fields.npz` | included file has a heavy binary or archive suffix (110738 bytes) |
| heavy_binary | `development/archived/mission_workspaces/cj12454/repo/benchmarks/case_pool/rayleigh_taylor_atwood05/artifacts/fields/fields_A050_l064_g2e-4.npz` | included file has a heavy binary or archive suffix (497823 bytes) |
| heavy_binary | `development/archived/mission_workspaces/cj12454/repo/benchmarks/case_pool/taylor_green_3d/artifacts/field_primary.npz` | included file has a heavy binary or archive suffix (32691 bytes) |
| heavy_binary | `development/archived/scratch/pilot_rotation_60.npy` | included file has a heavy binary or archive suffix (49280 bytes) |
| heavy_binary | `development/audit/m21631/audit_repro/field.npz` | included file has a heavy binary or archive suffix (72456 bytes) |
| heavy_binary | `development/evidence/m20231/GAP-DIFFLBM-ADJOINT-VERDICT/run_full/fields.npz` | included file has a heavy binary or archive suffix (133314 bytes) |
| heavy_binary | `development/evidence/m20231/GAP-DIFFLBM-ADJOINT-VERDICT/run_r1/fields.npz` | included file has a heavy binary or archive suffix (74946 bytes) |
| heavy_binary | `development/evidence/m20231/repro_cj2577/fields.npz` | included file has a heavy binary or archive suffix (100674 bytes) |
| heavy_binary | `development/evidence/m33767/t1-l2-poisson-mms/fields.npz` | included file has a heavy binary or archive suffix (30153 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00000.dat` | included file has a heavy binary or archive suffix (19836 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00100.dat` | included file has a heavy binary or archive suffix (35644 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00200.dat` | included file has a heavy binary or archive suffix (35697 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00300.dat` | included file has a heavy binary or archive suffix (35560 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00400.dat` | included file has a heavy binary or archive suffix (35818 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00500.dat` | included file has a heavy binary or archive suffix (35666 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00600.dat` | included file has a heavy binary or archive suffix (35628 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00700.dat` | included file has a heavy binary or archive suffix (35752 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00800.dat` | included file has a heavy binary or archive suffix (35556 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00900.dat` | included file has a heavy binary or archive suffix (35818 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01000.dat` | included file has a heavy binary or archive suffix (35608 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01100.dat` | included file has a heavy binary or archive suffix (35584 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01200.dat` | included file has a heavy binary or archive suffix (35664 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01300.dat` | included file has a heavy binary or archive suffix (35796 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01400.dat` | included file has a heavy binary or archive suffix (35724 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01500.dat` | included file has a heavy binary or archive suffix (35580 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01600.dat` | included file has a heavy binary or archive suffix (35629 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01700.dat` | included file has a heavy binary or archive suffix (35724 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01800.dat` | included file has a heavy binary or archive suffix (35664 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01900.dat` | included file has a heavy binary or archive suffix (35708 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02000.dat` | included file has a heavy binary or archive suffix (35624 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02100.dat` | included file has a heavy binary or archive suffix (35696 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02200.dat` | included file has a heavy binary or archive suffix (35632 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02300.dat` | included file has a heavy binary or archive suffix (35731 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02400.dat` | included file has a heavy binary or archive suffix (35659 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02500.dat` | included file has a heavy binary or archive suffix (35656 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02600.dat` | included file has a heavy binary or archive suffix (35372 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02700.dat` | included file has a heavy binary or archive suffix (35800 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02800.dat` | included file has a heavy binary or archive suffix (35680 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02900.dat` | included file has a heavy binary or archive suffix (35760 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_03000.dat` | included file has a heavy binary or archive suffix (35607 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_03100.dat` | included file has a heavy binary or archive suffix (35768 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/m17819/smoke/field.npz` | included file has a heavy binary or archive suffix (9756 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/m18786/geometric_ghost_110.npz` | included file has a heavy binary or archive suffix (36100 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/m18786/geometric_ghost_90.npz` | included file has a heavy binary or archive suffix (36100 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/m18786/neumann_flux_110.npz` | included file has a heavy binary or archive suffix (36100 bytes) |
| heavy_binary | `development/experiments/archived/workspaces/m21672/cj3613/cj3613/repo/.m17819_scratch/smoke/field.npz` | included file has a heavy binary or archive suffix (9756 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00000.dat` | included file has a heavy binary or archive suffix (19836 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00100.dat` | included file has a heavy binary or archive suffix (35644 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00200.dat` | included file has a heavy binary or archive suffix (35697 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00300.dat` | included file has a heavy binary or archive suffix (35560 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00400.dat` | included file has a heavy binary or archive suffix (35818 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00500.dat` | included file has a heavy binary or archive suffix (35666 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00600.dat` | included file has a heavy binary or archive suffix (35628 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00700.dat` | included file has a heavy binary or archive suffix (35752 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00800.dat` | included file has a heavy binary or archive suffix (35556 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00900.dat` | included file has a heavy binary or archive suffix (35818 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01000.dat` | included file has a heavy binary or archive suffix (35608 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01100.dat` | included file has a heavy binary or archive suffix (35584 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01200.dat` | included file has a heavy binary or archive suffix (35664 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01300.dat` | included file has a heavy binary or archive suffix (35796 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01400.dat` | included file has a heavy binary or archive suffix (35724 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01500.dat` | included file has a heavy binary or archive suffix (35580 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01600.dat` | included file has a heavy binary or archive suffix (35629 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01700.dat` | included file has a heavy binary or archive suffix (35724 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01800.dat` | included file has a heavy binary or archive suffix (35664 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01900.dat` | included file has a heavy binary or archive suffix (35708 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02000.dat` | included file has a heavy binary or archive suffix (35624 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02100.dat` | included file has a heavy binary or archive suffix (35696 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02200.dat` | included file has a heavy binary or archive suffix (35632 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02300.dat` | included file has a heavy binary or archive suffix (35731 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02400.dat` | included file has a heavy binary or archive suffix (35659 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02500.dat` | included file has a heavy binary or archive suffix (35656 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02600.dat` | included file has a heavy binary or archive suffix (35372 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02700.dat` | included file has a heavy binary or archive suffix (35800 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02800.dat` | included file has a heavy binary or archive suffix (35680 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02900.dat` | included file has a heavy binary or archive suffix (35760 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03000.dat` | included file has a heavy binary or archive suffix (35607 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03100.dat` | included file has a heavy binary or archive suffix (35768 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03200.dat` | included file has a heavy binary or archive suffix (35730 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03300.dat` | included file has a heavy binary or archive suffix (35744 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03400.dat` | included file has a heavy binary or archive suffix (35324 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03500.dat` | included file has a heavy binary or archive suffix (35363 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03600.dat` | included file has a heavy binary or archive suffix (35712 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03700.dat` | included file has a heavy binary or archive suffix (35611 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03800.dat` | included file has a heavy binary or archive suffix (35463 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03900.dat` | included file has a heavy binary or archive suffix (35627 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04000.dat` | included file has a heavy binary or archive suffix (35655 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04100.dat` | included file has a heavy binary or archive suffix (35639 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04200.dat` | included file has a heavy binary or archive suffix (35615 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04300.dat` | included file has a heavy binary or archive suffix (35639 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04400.dat` | included file has a heavy binary or archive suffix (35639 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04500.dat` | included file has a heavy binary or archive suffix (35627 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04600.dat` | included file has a heavy binary or archive suffix (35595 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04700.dat` | included file has a heavy binary or archive suffix (35639 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04800.dat` | included file has a heavy binary or archive suffix (35611 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04900.dat` | included file has a heavy binary or archive suffix (35627 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05000.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05100.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05200.dat` | included file has a heavy binary or archive suffix (35611 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05300.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05400.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05500.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05600.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05700.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05800.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05900.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_06000.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_06100.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_06200.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_06300.dat` | included file has a heavy binary or archive suffix (35603 bytes) |
| heavy_binary | `development/legacy/TensorLBM/artifacts/xval_aa_pattern/cavity_accept_field_L128.npz` | included file has a heavy binary or archive suffix (258941 bytes) |
| heavy_binary | `development/legacy/TensorLBM/artifacts/xval_aa_pattern/cavity_accept_field_L32.npz` | included file has a heavy binary or archive suffix (18750 bytes) |
| heavy_binary | `development/legacy/TensorLBM/artifacts/xval_zouhe/field_pp_H16.npz` | included file has a heavy binary or archive suffix (40727 bytes) |
| heavy_binary | `development/legacy/TensorLBM/artifacts/xval_zouhe/field_pp_H24.npz` | included file has a heavy binary or archive suffix (43175 bytes) |
| heavy_binary | `development/legacy/TensorLBM/artifacts/xval_zouhe/indep_field_H16.npz` | included file has a heavy binary or archive suffix (17865 bytes) |
| heavy_binary | `development/legacy/TensorLBM/src/tensorlbm/verification/xval/refdata/poiseuille_2d_H16_v1.npz` | included file has a heavy binary or archive suffix (1810 bytes) |
| heavy_binary | `development/legacy/TensorLBM/xval/XVAL-LBM-BITWISE-REFDATA-REGRESSION-PLUS-BENCHMAR/refdata_demo/cav_demo_v1.npz` | included file has a heavy binary or archive suffix (2138 bytes) |
| heavy_binary | `development/verification/benchmark_method_selection/runs/A1_D10/trace.npz` | included file has a heavy binary or archive suffix (855270 bytes) |
| heavy_binary | `development/verification/benchmark_method_selection/runs/A2_D10/trace.npz` | included file has a heavy binary or archive suffix (859073 bytes) |
| heavy_binary | `development/verification/benchmark_method_selection/runs/A4_D10/trace.npz` | included file has a heavy binary or archive suffix (860823 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/geometric_ghost__th045.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (564 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/geometric_ghost__th070.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (16257 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/geometric_ghost__th090.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (17858 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/geometric_ghost__th110.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (18966 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/geometric_ghost__th135.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (19826 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/neumann_flux__th045.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (2530 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/neumann_flux__th070.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (16295 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/neumann_flux__th090.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (17858 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/neumann_flux__th110.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (18930 bytes) |
| heavy_binary | `development/verification/contact-angle/round-3/runs_r3/neumann_flux__th135.0__baseline__xi3.npz` | included file has a heavy binary or archive suffix (19590 bytes) |
| heavy_binary | `development/verification/contact-angle/wall-orientation/runs_112/contact__th090.0__bottom/phi.npz` | included file has a heavy binary or archive suffix (53857 bytes) |
| heavy_binary | `development/verification/contact-angle/wall-orientation/runs_112/contact__th090.0__left/phi.npz` | included file has a heavy binary or archive suffix (55282 bytes) |
| heavy_binary | `development/verification/contact-angle/wall-orientation/runs_112/wall_order__th090.0__bottom/phi.npz` | included file has a heavy binary or archive suffix (53857 bytes) |
| heavy_binary | `development/verification/mass_exchange_selector/artifacts/states_A_repo_a16.npz` | included file has a heavy binary or archive suffix (55902 bytes) |
| heavy_binary | `development/verification/mass_exchange_selector/artifacts/states_B_ossFixed_a16.npz` | included file has a heavy binary or archive suffix (94847 bytes) |
| heavy_binary | `development/verification/mcmp_cross_force_operator/artifacts/xval_profiles.npz` | included file has a heavy binary or archive suffix (39610 bytes) |
| heavy_binary | `development/verification/mcmp_two_component_cross_force/artifacts/fields.npz` | included file has a heavy binary or archive suffix (7180 bytes) |
| heavy_binary | `development/verification/peng-robinson-pseudopotential/artifacts/snapshot.npz` | included file has a heavy binary or archive suffix (138177 bytes) |
| heavy_binary | `development/verification/pointwise_reference_regression/historical_campaign/d3q19/refdata/pointwise_d3q19_v1.npz` | included file has a heavy binary or archive suffix (869663 bytes) |
| heavy_binary | `development/verification/pointwise_reference_regression/stepwise/refdata/pointwise_stepwise_d2q9_v1.npz` | included file has a heavy binary or archive suffix (253777 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/fields.npz` | included file has a heavy binary or archive suffix (39041 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000000.dat` | included file has a heavy binary or archive suffix (305 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000001.dat` | included file has a heavy binary or archive suffix (336 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000002.dat` | included file has a heavy binary or archive suffix (370 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000003.dat` | included file has a heavy binary or archive suffix (394 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000004.dat` | included file has a heavy binary or archive suffix (420 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000005.dat` | included file has a heavy binary or archive suffix (444 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000006.dat` | included file has a heavy binary or archive suffix (472 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000007.dat` | included file has a heavy binary or archive suffix (502 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000008.dat` | included file has a heavy binary or archive suffix (520 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000009.dat` | included file has a heavy binary or archive suffix (550 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000010.dat` | included file has a heavy binary or archive suffix (576 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000011.dat` | included file has a heavy binary or archive suffix (600 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000012.dat` | included file has a heavy binary or archive suffix (628 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000013.dat` | included file has a heavy binary or archive suffix (655 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000014.dat` | included file has a heavy binary or archive suffix (678 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000015.dat` | included file has a heavy binary or archive suffix (708 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000016.dat` | included file has a heavy binary or archive suffix (722 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000017.dat` | included file has a heavy binary or archive suffix (716 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000018.dat` | included file has a heavy binary or archive suffix (714 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000019.dat` | included file has a heavy binary or archive suffix (718 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12/gaussian_1d_magic12000020.dat` | included file has a heavy binary or archive suffix (710 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000000.dat` | included file has a heavy binary or archive suffix (447 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000001.dat` | included file has a heavy binary or archive suffix (488 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000002.dat` | included file has a heavy binary or archive suffix (531 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000003.dat` | included file has a heavy binary or archive suffix (569 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000004.dat` | included file has a heavy binary or archive suffix (604 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000005.dat` | included file has a heavy binary or archive suffix (646 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000006.dat` | included file has a heavy binary or archive suffix (691 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000007.dat` | included file has a heavy binary or archive suffix (725 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000008.dat` | included file has a heavy binary or archive suffix (759 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000009.dat` | included file has a heavy binary or archive suffix (807 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000010.dat` | included file has a heavy binary or archive suffix (847 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000011.dat` | included file has a heavy binary or archive suffix (888 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000012.dat` | included file has a heavy binary or archive suffix (928 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000013.dat` | included file has a heavy binary or archive suffix (971 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000014.dat` | included file has a heavy binary or archive suffix (1006 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000015.dat` | included file has a heavy binary or archive suffix (1049 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000016.dat` | included file has a heavy binary or archive suffix (1069 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000017.dat` | included file has a heavy binary or archive suffix (1061 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000018.dat` | included file has a heavy binary or archive suffix (1067 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000019.dat` | included file has a heavy binary or archive suffix (1061 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic12_hi/gaussian_1d_magic12000020.dat` | included file has a heavy binary or archive suffix (1061 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000000.dat` | included file has a heavy binary or archive suffix (305 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000001.dat` | included file has a heavy binary or archive suffix (343 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000002.dat` | included file has a heavy binary or archive suffix (369 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000003.dat` | included file has a heavy binary or archive suffix (394 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000004.dat` | included file has a heavy binary or archive suffix (430 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000005.dat` | included file has a heavy binary or archive suffix (451 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000006.dat` | included file has a heavy binary or archive suffix (486 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000007.dat` | included file has a heavy binary or archive suffix (512 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000008.dat` | included file has a heavy binary or archive suffix (541 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000009.dat` | included file has a heavy binary or archive suffix (566 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000010.dat` | included file has a heavy binary or archive suffix (598 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000011.dat` | included file has a heavy binary or archive suffix (623 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000012.dat` | included file has a heavy binary or archive suffix (655 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000013.dat` | included file has a heavy binary or archive suffix (678 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000014.dat` | included file has a heavy binary or archive suffix (714 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000015.dat` | included file has a heavy binary or archive suffix (740 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000016.dat` | included file has a heavy binary or archive suffix (755 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000017.dat` | included file has a heavy binary or archive suffix (754 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000018.dat` | included file has a heavy binary or archive suffix (754 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000019.dat` | included file has a heavy binary or archive suffix (747 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6/gaussian_1d_magic6000020.dat` | included file has a heavy binary or archive suffix (755 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000000.dat` | included file has a heavy binary or archive suffix (429 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000001.dat` | included file has a heavy binary or archive suffix (488 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000002.dat` | included file has a heavy binary or archive suffix (533 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000003.dat` | included file has a heavy binary or archive suffix (573 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000004.dat` | included file has a heavy binary or archive suffix (614 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000005.dat` | included file has a heavy binary or archive suffix (654 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000006.dat` | included file has a heavy binary or archive suffix (700 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000007.dat` | included file has a heavy binary or archive suffix (743 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000008.dat` | included file has a heavy binary or archive suffix (786 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000009.dat` | included file has a heavy binary or archive suffix (825 bytes) |
| heavy_binary | `development/verification/trt_lambda_magic/gaussian_1d_magic6_hi/gaussian_1d_magic6000010.dat` | included file has a heavy binary or archive suffix (869 bytes) |
| heavy_binary | `development/verification/young_laplace_analytic/artifacts/hero_fields.npz` | included file has a heavy binary or archive suffix (12730 bytes) |
| heavy_binary | `docs/audits/spherical_entry_20261118/histories.zip` | included file has a heavy binary or archive suffix (1284599 bytes) |
| heavy_binary | `docs/benchmarks/tutorials/figs/cavity_natural_convection/data/fields_n128.npz` | included file has a heavy binary or archive suffix (243078 bytes) |
| heavy_binary | `docs/benchmarks/tutorials/figs/cavity_natural_convection/data/fields_n256.npz` | included file has a heavy binary or archive suffix (946923 bytes) |
| heavy_binary | `docs/benchmarks/tutorials/figs/cavity_natural_convection/data/fields_n64.npz` | included file has a heavy binary or archive suffix (64315 bytes) |
| heavy_binary | `docs/board_audit/m17664/audit_fields.npz` | included file has a heavy binary or archive suffix (321166 bytes) |
| heavy_binary | `docs/board_audit/m17747/evidence/m17747_repro_D10.npz` | included file has a heavy binary or archive suffix (2386 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/capsule_r12_L20_30_30_50.dat` | included file has a heavy binary or archive suffix (90000 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/capsule_r12_L20_30_30_50_oss.dat` | included file has a heavy binary or archive suffix (90000 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/slab_t4_gap24_20_32_40.dat` | included file has a heavy binary or archive suffix (51200 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/slab_t4_gap24_20_32_40_oss.dat` | included file has a heavy binary or archive suffix (51200 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/sphere_pack_r8_24_56_24.dat` | included file has a heavy binary or archive suffix (64512 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/sphere_pack_r8_24_56_24_oss.dat` | included file has a heavy binary or archive suffix (64512 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/two_segment_L_20_48_80.dat` | included file has a heavy binary or archive suffix (153600 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/two_segment_L_20_48_80_oss.dat` | included file has a heavy binary or archive suffix (153600 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/two_segment_L_nw_padded_24_48_80.dat` | included file has a heavy binary or archive suffix (184320 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/two_segment_L_nw_padded_24_48_80_oss.dat` | included file has a heavy binary or archive suffix (184320 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/two_segment_V_20_48_80.dat` | included file has a heavy binary or archive suffix (153600 bytes) |
| heavy_binary | `docs/board_audit/m17962/preserved_m17894/runs_xval_edt_two_segment/geometry/two_segment_V_20_48_80_oss.dat` | included file has a heavy binary or archive suffix (153600 bytes) |
| heavy_binary | `docs/board_audit/m18219/refs/artifacts/arm_N128_g6_exp.npz` | included file has a heavy binary or archive suffix (16543 bytes) |
| heavy_binary | `docs/board_audit/m18219/refs/artifacts/arm_N64_g5_exp.npz` | included file has a heavy binary or archive suffix (5647 bytes) |
| heavy_binary | `docs/board_audit/m18219/refs/artifacts/arm_N64_g6_exp.npz` | included file has a heavy binary or archive suffix (4911 bytes) |
| heavy_binary | `docs/board_audit/m18219/refs/artifacts/arm_N64_g6_linear.npz` | included file has a heavy binary or archive suffix (32122 bytes) |
| heavy_binary | `docs/board_audit/m18219/refs/artifacts/oss_cases.npz` | included file has a heavy binary or archive suffix (110379 bytes) |
| heavy_binary | `docs/m31630/field_D20.npz` | included file has a heavy binary or archive suffix (493619 bytes) |
| heavy_binary | `docs/m33322/evidence/nx129/profiles.npz` | included file has a heavy binary or archive suffix (205996 bytes) |
| heavy_binary | `docs/m33322/evidence/nx65/profiles.npz` | included file has a heavy binary or archive suffix (55468 bytes) |
| heavy_binary | `docs/m34225/fields.npz` | included file has a heavy binary or archive suffix (2007433 bytes) |
| heavy_binary | `docs/m35570/series/field_local_field_D20.npz` | included file has a heavy binary or archive suffix (390104 bytes) |
| heavy_binary | `docs/m35570/series/series_confirm_D40.npz` | included file has a heavy binary or archive suffix (277575 bytes) |
| heavy_binary | `docs/m35570/series/series_local_field_D20.npz` | included file has a heavy binary or archive suffix (63592 bytes) |
| heavy_binary | `docs/m35570/series/series_long_D40.npz` | included file has a heavy binary or archive suffix (384528 bytes) |
| heavy_binary | `docs/m35570/series/series_repro_D28.npz` | included file has a heavy binary or archive suffix (204062 bytes) |
| heavy_binary | `docs/m35570/series/series_res_D48.npz` | included file has a heavy binary or archive suffix (332701 bytes) |
| heavy_binary | `docs/m35570/series/series_seed_D20_a001.npz` | included file has a heavy binary or archive suffix (143662 bytes) |
| heavy_binary | `docs/m35570/series/series_seed_D20_a005.npz` | included file has a heavy binary or archive suffix (143646 bytes) |
| heavy_binary | `docs/m35570/series/series_seed_D20_a020.npz` | included file has a heavy binary or archive suffix (143652 bytes) |
| heavy_binary | `docs/m35570/series/series_tau_D40_u006.npz` | included file has a heavy binary or archive suffix (381722 bytes) |
| heavy_binary | `models/suboff_v0.3.pt` | included file has a heavy binary or archive suffix (15901363 bytes) |
| heavy_binary | `src/tensorlbm/verification/xval/refdata/poiseuille_2d_H16_v1.npz` | included file has a heavy binary or archive suffix (1810 bytes) |
| heavy_binary | `tests/reference/cavity_re100_nx33_u0.1_s300.npz` | included file has a heavy binary or archive suffix (29380 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/e3diag.log` | included path is under a run/output working directory (1184 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/r5.log` | included path is under a run/output working directory (1384 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/r5_v2.log` | included path is under a run/output working directory (1257 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/t0.log` | included path is under a run/output working directory (312 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/t1.log` | included path is under a run/output working directory (1874 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/t1_v2.log` | included path is under a run/output working directory (1872 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/t2.log` | included path is under a run/output working directory (660 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/t3.log` | included path is under a run/output working directory (9033 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/phase1/logs/t3_smoke.log` | included path is under a run/output working directory (1026 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/probe/logs/p1.log` | included path is under a run/output working directory (1244 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/probe/logs/p2.log` | included path is under a run/output working directory (689 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/probe/logs/p3.log` | included path is under a run/output working directory (598 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/probe/logs/p4_r0.log` | included path is under a run/output working directory (720 bytes) |
| run_artifact | `benchmarks/archived/xh_hybrid_20261006/probe/logs/p4_r1.log` | included path is under a run/output working directory (714 bytes) |
| run_artifact | `benchmarks/miz_coupling/results/acceptance.json` | included path is under a run/output working directory (50432 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R1_plate200_bgk_tau053.json` | included path is under a run/output working directory (27371 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R1p_plate200_bgk_tau053.json` | included path is under a run/output working directory (29462 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R2_plate200_trt_lam3_16.json` | included path is under a run/output working directory (27388 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R2p_plate200_trt_lam3_16.json` | included path is under a run/output working directory (29484 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R3_plate400_trt_lam3_16.json` | included path is under a run/output working directory (32154 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R3p_plate400_trt_lam3_16.json` | included path is under a run/output working directory (35646 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R4_plate400_bgk_tau053.json` | included path is under a run/output working directory (32124 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R4p_plate400_bgk_tau053.json` | included path is under a run/output working directory (35614 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R5p_plate400_y1600_bgk.json` | included path is under a run/output working directory (38265 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/results/R6p_plate400_y1600_trt.json` | included path is under a run/output working directory (38280 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/A.json` | included path is under a run/output working directory (1239 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/A_mid_zouhe.log` | included path is under a run/output working directory (2236 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/B.json` | included path is under a run/output working directory (1243 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/B_mid_conv.log` | included path is under a run/output working directory (2240 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/C.json` | included path is under a run/output working directory (858 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/C_bot_conv.log` | included path is under a run/output working directory (1855 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/D.json` | included path is under a run/output working directory (862 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/D_bot_zouhe.log` | included path is under a run/output working directory (1859 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/M1.log` | included path is under a run/output working directory (94683 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/M1_mid_hires.json` | included path is under a run/output working directory (93188 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/M2.log` | included path is under a run/output working directory (116760 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/M2_bot_hires.json` | included path is under a run/output working directory (115262 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/S1.log` | included path is under a run/output working directory (94597 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/S1_bot_zouhe.json` | included path is under a run/output working directory (93178 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/S2.log` | included path is under a run/output working directory (94600 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/S2_bot_conv.json` | included path is under a run/output working directory (93176 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/S3.log` | included path is under a run/output working directory (56062 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/S3_mid_zouhe.json` | included path is under a run/output working directory (54653 bytes) |
| run_artifact | `benchmarks/pending/blasius_flat_plate/runs/diag.log` | included path is under a run/output working directory (8864 bytes) |
| run_artifact | `benchmarks/pending/channel_turb_3d/runs/128x32/result.json` | included path is under a run/output working directory (2006 bytes) |
| run_artifact | `benchmarks/pending/channel_turb_3d/runs/128x32/run_metadata.json` | included path is under a run/output working directory (4558 bytes) |
| run_artifact | `benchmarks/pending/channel_turb_3d/runs/128x32/velocity_profile.csv` | included path is under a run/output working directory (1491 bytes) |
| run_artifact | `benchmarks/pending/channel_turb_3d/runs/256x64/result.json` | included path is under a run/output working directory (3125 bytes) |
| run_artifact | `benchmarks/pending/channel_turb_3d/runs/256x64/run_metadata.json` | included path is under a run/output working directory (4566 bytes) |
| run_artifact | `benchmarks/pending/channel_turb_3d/runs/256x64/velocity_profile.csv` | included path is under a run/output working directory (3794 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a16_ap0.log` | included path is under a run/output working directory (3698 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a16_ap1.log` | included path is under a run/output working directory (3698 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_ap0.log` | included path is under a run/output working directory (2943 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_ap1.log` | included path is under a run/output working directory (2943 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_rg0.001_ap1.log` | included path is under a run/output working directory (2977 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_rg0.01_ap1.log` | included path is under a run/output working directory (2976 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_rg0.1_ap1.log` | included path is under a run/output working directory (2975 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_rg0.2_ap1.log` | included path is under a run/output working directory (1789 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_rg0.35_ap1.log` | included path is under a run/output working directory (1789 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_rg0.5_ap1.log` | included path is under a run/output working directory (2076 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_rg0.7_ap1.log` | included path is under a run/output working directory (2075 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/a8_rg0.9_ap1.log` | included path is under a run/output working directory (2074 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/probe_g0_ap1.log` | included path is under a run/output working directory (2519 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/probe_g1e-4_ap1.log` | included path is under a run/output working directory (2534 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/static_g0_ap0.log` | included path is under a run/output working directory (1212 bytes) |
| run_artifact | `benchmarks/pending/dam_break_3d_mm/logs/static_g0_ap1.log` | included path is under a run/output working directory (1212 bytes) |
| run_artifact | `benchmarks/pending/naca_0012/logs/case_C128.json` | included path is under a run/output working directory (1430 bytes) |
| run_artifact | `benchmarks/pending/naca_0012/logs/case_C64.json` | included path is under a run/output working directory (1413 bytes) |
| run_artifact | `benchmarks/pending/naca_0012/logs/run_C128.log` | included path is under a run/output working directory (2793 bytes) |
| run_artifact | `benchmarks/pending/naca_0012/logs/run_C64.log` | included path is under a run/output working directory (2765 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/gate2_extrapolate.log` | included path is under a run/output working directory (518 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/gate_extrapolate.log` | included path is under a run/output working directory (930 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/gate_watch.log` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/gate_watch2.log` | included path is under a run/output working directory (89397 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/geom_selftest.log` | included path is under a run/output working directory (1153 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue1.log` | included path is under a run/output working directory (455 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_a.log` | included path is under a run/output working directory (1723 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_b.log` | included path is under a run/output working directory (1808 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_c.log` | included path is under a run/output working directory (1731 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext.log` | included path is under a run/output working directory (22 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.4_nx1536.log` | included path is under a run/output working directory (133 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.4_nx1792.log` | included path is under a run/output working directory (133 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.5_nx1536.log` | included path is under a run/output working directory (132 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.5_nx1792.log` | included path is under a run/output working directory (133 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.6_nx1792.log` | included path is under a run/output working directory (134 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.6_nx2304.log` | included path is under a run/output working directory (134 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.7_nx2048.log` | included path is under a run/output working directory (135 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.7_nx3072.log` | included path is under a run/output working directory (136 bytes) |
| run_artifact | `benchmarks/pending/permeability_fibrous/hex_ref_gate/out/logs/queue_sq_ext_vf0.7_nx4096.log` | included path is under a run/output working directory (140 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/ext_f_ny256_arm0.95.json` | included path is under a run/output working directory (1167 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/ext_f_ny256_arm1.05.json` | included path is under a run/output working directory (1123 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm0.85.json` | included path is under a run/output working directory (1144 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm0.95.json` | included path is under a run/output working directory (1139 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm1.0.json` | included path is under a run/output working directory (1186 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm1.05.json` | included path is under a run/output working directory (1171 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm1.15.json` | included path is under a run/output working directory (1137 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny128_arm1.3.json` | included path is under a run/output working directory (1131 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm0.85.json` | included path is under a run/output working directory (1131 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm0.95.json` | included path is under a run/output working directory (1166 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm1.0.json` | included path is under a run/output working directory (1133 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm1.05.json` | included path is under a run/output working directory (1127 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm1.15.json` | included path is under a run/output working directory (1164 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny256_arm1.3.json` | included path is under a run/output working directory (1123 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm0.85.json` | included path is under a run/output working directory (1130 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm0.95.json` | included path is under a run/output working directory (1134 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm1.0.json` | included path is under a run/output working directory (1141 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm1.05.json` | included path is under a run/output working directory (1123 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm1.15.json` | included path is under a run/output working directory (1121 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/formal/results/f_ny64_arm1.3.json` | included path is under a run/output working directory (1121 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2fp64_ny64_arm0.85.json` | included path is under a run/output working directory (787 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2fp64_ny64_arm0.95.json` | included path is under a run/output working directory (791 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2fp64_ny64_arm1.05.json` | included path is under a run/output working directory (785 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2fp64_ny64_arm1.15.json` | included path is under a run/output working directory (781 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny128_arm0.95.json` | included path is under a run/output working directory (818 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny128_arm1.3.json` | included path is under a run/output working directory (793 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm0.85.json` | included path is under a run/output working directory (795 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm0.95.json` | included path is under a run/output working directory (801 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm1.05.json` | included path is under a run/output working directory (815 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm1.15.json` | included path is under a run/output working directory (791 bytes) |
| run_artifact | `benchmarks/pending/rayleigh_benard/w11/probe/results/p2m_ny64_arm1.3.json` | included path is under a run/output working directory (817 bytes) |
| run_artifact | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/logs/rti_g0.log` | included path is under a run/output working directory (2092 bytes) |
| run_artifact | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/logs/rti_g0_fp32.log` | included path is under a run/output working directory (56 bytes) |
| run_artifact | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/logs/rti_g0_fp32_droplets.log` | included path is under a run/output working directory (145 bytes) |
| run_artifact | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/logs/rti_g0_fp32_droplets_attempt1.log` | included path is under a run/output working directory (146 bytes) |
| run_artifact | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/logs/rti_g1.log` | included path is under a run/output working directory (673 bytes) |
| run_artifact | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/logs/rti_g2.log` | included path is under a run/output working directory (2425 bytes) |
| run_artifact | `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/logs/rti_post_gpu.log` | included path is under a run/output working directory (653 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/beta_compare.png` | included path is under a run/output working directory (67200 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/beta_curve.csv` | included path is under a run/output working directory (22 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/beta_curve.png` | included path is under a run/output working directory (40633 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/beta_eulerian.csv` | included path is under a run/output working directory (2217 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/history.png` | included path is under a run/output working directory (48061 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/ice_profile.csv` | included path is under a run/output working directory (153 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/ice_shape.png` | included path is under a run/output working directory (36847 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/b1_prod/icing_metrics.json` | included path is under a run/output working directory (3813 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/beta_compare.png` | included path is under a run/output working directory (66480 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/beta_curve.csv` | included path is under a run/output working directory (22 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/beta_curve.png` | included path is under a run/output working directory (40633 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/beta_eulerian.csv` | included path is under a run/output working directory (2362 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/history.png` | included path is under a run/output working directory (45360 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/ice_profile.csv` | included path is under a run/output working directory (86 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/ice_shape.png` | included path is under a run/output working directory (36351 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc025/icing_metrics.json` | included path is under a run/output working directory (3623 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/beta_compare.png` | included path is under a run/output working directory (67314 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/beta_curve.csv` | included path is under a run/output working directory (22 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/beta_curve.png` | included path is under a run/output working directory (40633 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/beta_eulerian.csv` | included path is under a run/output working directory (2092 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/history.png` | included path is under a run/output working directory (45982 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/ice_profile.csv` | included path is under a run/output working directory (238 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/ice_shape.png` | included path is under a run/output working directory (37528 bytes) |
| run_artifact | `benchmarks/verified/aircraft_icing_naca0012_rime/evidence/sdaa_sweep/runs/m20_lwc10/icing_metrics.json` | included path is under a run/output working directory (3797 bytes) |
| run_artifact | `benchmarks/verified/sphere_re100_d3q27/evidence/sdaa_sweep/logs/probe.log` | included path is under a run/output working directory (1223 bytes) |
| run_artifact | `benchmarks/verified/sphere_re100_d3q27/evidence/sdaa_sweep/logs/sweep.log` | included path is under a run/output working directory (2513 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/D16.log` | included path is under a run/output working directory (1281 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/D20.log` | included path is under a run/output working directory (1281 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/D24.log` | included path is under a run/output working directory (1283 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/D28.log` | included path is under a run/output working directory (1290 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/D30.log` | included path is under a run/output working directory (1291 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/memD28.log` | included path is under a run/output working directory (1056 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/memD30.log` | included path is under a run/output working directory (1056 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/memD32.log` | included path is under a run/output working directory (2146 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/memD34.log` | included path is under a run/output working directory (2135 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/memD36.log` | included path is under a run/output working directory (2154 bytes) |
| run_artifact | `benchmarks/verified/sphere_re200/logs/watch.log` | included path is under a run/output working directory (55658 bytes) |
| run_artifact | `development/archived/historical_runs/fs_aprime_20260929/runs/fs_aprime_20260929/aprime_iso_g0.json` | included path is under a run/output working directory (575 bytes) |
| run_artifact | `development/archived/historical_runs/fs_aprime_20260929/runs/fs_aprime_20260929/aprime_n3_g0.json` | included path is under a run/output working directory (955 bytes) |
| run_artifact | `development/archived/historical_runs/fs_aprime_20260929/runs/fs_aprime_20260929/legacy_g0.json` | included path is under a run/output working directory (954 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/fill_report.py` | included path is under a run/output working directory (4127 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/kb_probe.py` | included path is under a run/output working directory (1028 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/kb_probe2.py` | included path is under a run/output working directory (756 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/make_report_figures.py` | included path is under a run/output working directory (4648 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/make_verdict_sql.py` | included path is under a run/output working directory (6343 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/model_matrix_integration.py` | included path is under a run/output working directory (5278 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/probe_cascaded.py` | included path is under a run/output working directory (1853 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/probe_numpy.py` | included path is under a run/output working directory (997 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/pyproject.toml` | included path is under a run/output working directory (5567 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/lbm/__init__.py` | included path is under a run/output working directory (70 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/lbm/boundary/__init__.py` | included path is under a run/output working directory (379 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/lbm/boundary/spherical_force.py` | included path is under a run/output working directory (206 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/lbm/collision/__init__.py` | included path is under a run/output working directory (446 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/lbm/collision/d3q27.py` | included path is under a run/output working directory (181 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/__init__.py` | included path is under a run/output working directory (130177 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/_airfoil_benchmark_legacy.py` | included path is under a run/output working directory (10587 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/_subvoxel_cutcell.py` | included path is under a run/output working directory (27674 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/_version.py` | included path is under a run/output working directory (22 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/_voxel_kernels.py` | included path is under a run/output working directory (23048 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/aa_fused_push_pull.py` | included path is under a run/output working directory (10023 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/aa_fused_push_pull_inplace.py` | included path is under a run/output working directory (10025 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/aa_fused_stream_collide.py` | included path is under a run/output working directory (9932 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/aa_layout.py` | included path is under a run/output working directory (14436 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/aa_pattern.py` | included path is under a run/output working directory (15752 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/accuracy_recommendation.py` | included path is under a run/output working directory (11171 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustic_beamforming.py` | included path is under a run/output working directory (13195 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustic_pulse_2d.py` | included path is under a run/output working directory (17780 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustic_streaming.py` | included path is under a run/output working directory (16869 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustic_wave.py` | included path is under a run/output working directory (13956 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustics.py` | included path is under a run/output working directory (18659 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustics_capability_contract.py` | included path is under a run/output working directory (21733 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustics_porous_absorber.py` | included path is under a run/output working directory (32015 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustics_rotating.py` | included path is under a run/output working directory (24695 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/acoustics_validation.py` | included path is under a run/output working directory (13629 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/actuator_disk.py` | included path is under a run/output working directory (15886 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/actuator_disk_selfpropulsion.py` | included path is under a run/output working directory (43516 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/actuator_line.py` | included path is under a run/output working directory (47436 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/adaptive_prism.py` | included path is under a run/output working directory (6384 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/adaptive_refinement.py` | included path is under a run/output working directory (50730 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/adjoint.py` | included path is under a run/output working directory (14340 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/adjoint_ootc/__init__.py` | included path is under a run/output working directory (1663 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/adjoint_ootc/bptt.py` | included path is under a run/output working directory (6483 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/adjoint_ootc/inversion.py` | included path is under a run/output working directory (9305 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/adjoint_ootc/lbm2d.py` | included path is under a run/output working directory (3205 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/adjoint_ootc/ootc.py` | included path is under a run/output working directory (5273 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/advanced_collision.py` | included path is under a run/output working directory (9914 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/advanced_collision_contract.py` | included path is under a run/output working directory (10628 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/advanced_collision_d3q19.py` | included path is under a run/output working directory (1116 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/aero_reference.py` | included path is under a run/output working directory (21360 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/__init__.py` | included path is under a run/output working directory (9045 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/active_learning.py` | included path is under a run/output working directory (82601 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/active_learning_grad.py` | included path is under a run/output working directory (34963 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/ai_les_platform_pipeline.py` | included path is under a run/output working directory (6355 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/anchor_selection.py` | included path is under a run/output working directory (8865 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/ckpt_bundle.py` | included path is under a run/output working directory (45594 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/cylinder_multimodal_data.py` | included path is under a run/output working directory (43638 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/cylinder_multimodal_model.py` | included path is under a run/output working directory (70240 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/database.py` | included path is under a run/output working directory (8030 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/dataset.py` | included path is under a run/output working directory (8148 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/drag_cond.py` | included path is under a run/output working directory (27322 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/drag_surrogate.py` | included path is under a run/output working directory (28630 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/field_borrow.py` | included path is under a run/output working directory (12502 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/field_provider.py` | included path is under a run/output working directory (28461 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/flow_field_loop.py` | included path is under a run/output working directory (42424 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/flow_transformer_platform_pipeline.py` | included path is under a run/output working directory (7056 bytes) |
| run_artifact | `development/archived/mission_workspaces/m29173/work/mm_stage/src/tensorlbm/ai/fno.py` | included path is under a run/output working directory (9594 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/cmp.py` | included path is under a run/output working directory (2510 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/diag1.py` | included path is under a run/output working directory (1046 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/diag2.py` | included path is under a run/output working directory (1402 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/diag3.py` | included path is under a run/output working directory (499 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/diag4.py` | included path is under a run/output working directory (1031 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/diag5.py` | included path is under a run/output working directory (1218 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/diag6.py` | included path is under a run/output working directory (1199 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/diag7.py` | included path is under a run/output working directory (1059 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/diag8.py` | included path is under a run/output working directory (631 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/flat.py` | included path is under a run/output working directory (1223 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/flat2.py` | included path is under a run/output working directory (1313 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/grid.py` | included path is under a run/output working directory (1515 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/lib_end2end.py` | included path is under a run/output working directory (1250 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/onestep.py` | included path is under a run/output working directory (1240 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/r1.py` | included path is under a run/output working directory (1174 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refport.py` | included path is under a run/output working directory (3811 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00000.dat` | included path is under a run/output working directory (19836 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00100.dat` | included path is under a run/output working directory (35644 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00200.dat` | included path is under a run/output working directory (35697 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00300.dat` | included path is under a run/output working directory (35560 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00400.dat` | included path is under a run/output working directory (35818 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00500.dat` | included path is under a run/output working directory (35666 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00600.dat` | included path is under a run/output working directory (35628 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00700.dat` | included path is under a run/output working directory (35752 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00800.dat` | included path is under a run/output working directory (35556 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_00900.dat` | included path is under a run/output working directory (35818 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01000.dat` | included path is under a run/output working directory (35608 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01100.dat` | included path is under a run/output working directory (35584 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01200.dat` | included path is under a run/output working directory (35664 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01300.dat` | included path is under a run/output working directory (35796 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01400.dat` | included path is under a run/output working directory (35724 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01500.dat` | included path is under a run/output working directory (35580 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01600.dat` | included path is under a run/output working directory (35629 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01700.dat` | included path is under a run/output working directory (35724 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01800.dat` | included path is under a run/output working directory (35664 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_01900.dat` | included path is under a run/output working directory (35708 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02000.dat` | included path is under a run/output working directory (35624 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02100.dat` | included path is under a run/output working directory (35696 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02200.dat` | included path is under a run/output working directory (35632 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02300.dat` | included path is under a run/output working directory (35731 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02400.dat` | included path is under a run/output working directory (35659 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02500.dat` | included path is under a run/output working directory (35656 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02600.dat` | included path is under a run/output working directory (35372 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02700.dat` | included path is under a run/output working directory (35800 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02800.dat` | included path is under a run/output working directory (35680 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_02900.dat` | included path is under a run/output working directory (35760 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_03000.dat` | included path is under a run/output working directory (35607 bytes) |
| run_artifact | `development/experiments/archived/workspaces/cj5697/repo/TensorLBM/_scratch/refrun/data/density_comp0_03100.dat` | included path is under a run/output working directory (35768 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/cmp.py` | included path is under a run/output working directory (2510 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/diag1.py` | included path is under a run/output working directory (1046 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/diag2.py` | included path is under a run/output working directory (1402 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/diag3.py` | included path is under a run/output working directory (499 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/diag4.py` | included path is under a run/output working directory (1031 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/diag5.py` | included path is under a run/output working directory (1218 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/diag6.py` | included path is under a run/output working directory (1199 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/diag7.py` | included path is under a run/output working directory (1059 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/diag8.py` | included path is under a run/output working directory (631 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/flat.py` | included path is under a run/output working directory (1223 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/flat2.py` | included path is under a run/output working directory (1313 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/grid.py` | included path is under a run/output working directory (1515 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/lib_end2end.py` | included path is under a run/output working directory (1250 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/onestep.py` | included path is under a run/output working directory (1240 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/r1.py` | included path is under a run/output working directory (1174 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refport.py` | included path is under a run/output working directory (3811 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00000.dat` | included path is under a run/output working directory (19836 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00100.dat` | included path is under a run/output working directory (35644 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00200.dat` | included path is under a run/output working directory (35697 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00300.dat` | included path is under a run/output working directory (35560 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00400.dat` | included path is under a run/output working directory (35818 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00500.dat` | included path is under a run/output working directory (35666 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00600.dat` | included path is under a run/output working directory (35628 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00700.dat` | included path is under a run/output working directory (35752 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00800.dat` | included path is under a run/output working directory (35556 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_00900.dat` | included path is under a run/output working directory (35818 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01000.dat` | included path is under a run/output working directory (35608 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01100.dat` | included path is under a run/output working directory (35584 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01200.dat` | included path is under a run/output working directory (35664 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01300.dat` | included path is under a run/output working directory (35796 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01400.dat` | included path is under a run/output working directory (35724 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01500.dat` | included path is under a run/output working directory (35580 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01600.dat` | included path is under a run/output working directory (35629 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01700.dat` | included path is under a run/output working directory (35724 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01800.dat` | included path is under a run/output working directory (35664 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_01900.dat` | included path is under a run/output working directory (35708 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02000.dat` | included path is under a run/output working directory (35624 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02100.dat` | included path is under a run/output working directory (35696 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02200.dat` | included path is under a run/output working directory (35632 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02300.dat` | included path is under a run/output working directory (35731 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02400.dat` | included path is under a run/output working directory (35659 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02500.dat` | included path is under a run/output working directory (35656 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02600.dat` | included path is under a run/output working directory (35372 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02700.dat` | included path is under a run/output working directory (35800 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02800.dat` | included path is under a run/output working directory (35680 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_02900.dat` | included path is under a run/output working directory (35760 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03000.dat` | included path is under a run/output working directory (35607 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03100.dat` | included path is under a run/output working directory (35768 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03200.dat` | included path is under a run/output working directory (35730 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03300.dat` | included path is under a run/output working directory (35744 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03400.dat` | included path is under a run/output working directory (35324 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03500.dat` | included path is under a run/output working directory (35363 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03600.dat` | included path is under a run/output working directory (35712 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03700.dat` | included path is under a run/output working directory (35611 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03800.dat` | included path is under a run/output working directory (35463 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_03900.dat` | included path is under a run/output working directory (35627 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04000.dat` | included path is under a run/output working directory (35655 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04100.dat` | included path is under a run/output working directory (35639 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04200.dat` | included path is under a run/output working directory (35615 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04300.dat` | included path is under a run/output working directory (35639 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04400.dat` | included path is under a run/output working directory (35639 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04500.dat` | included path is under a run/output working directory (35627 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04600.dat` | included path is under a run/output working directory (35595 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04700.dat` | included path is under a run/output working directory (35639 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04800.dat` | included path is under a run/output working directory (35611 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_04900.dat` | included path is under a run/output working directory (35627 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05000.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05100.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05200.dat` | included path is under a run/output working directory (35611 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05300.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05400.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05500.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05600.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05700.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05800.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_05900.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_06000.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_06100.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_06200.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/legacy/TensorLBM/_scratch/refrun/data/density_comp0_06300.dat` | included path is under a run/output working directory (35603 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/beta00025.json` | included path is under a run/output working directory (14452 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/beta00050.json` | included path is under a run/output working directory (14233 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/beta00100.json` | included path is under a run/output working directory (14101 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/beta00200.json` | included path is under a run/output working directory (11552 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/beta00400.json` | included path is under a run/output working directory (9881 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/kc0.05.json` | included path is under a run/output working directory (15324 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/kc0.10.json` | included path is under a run/output working directory (15373 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/kc0.20.json` | included path is under a run/output working directory (14228 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/kc0.40.json` | included path is under a run/output working directory (14407 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/kc1.00.json` | included path is under a run/output working directory (10891 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/shipped_kc10.json` | included path is under a run/output working directory (13565 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/spin01.5.json` | included path is under a run/output working directory (20976 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/spin05.0.json` | included path is under a run/output working directory (16903 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/spin10.0.json` | included path is under a run/output working directory (13537 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/spin20.0.json` | included path is under a run/output working directory (14848 bytes) |
| run_artifact | `development/verification/addedmass_kc_response_envelope/runs/spin30.0.json` | included path is under a run/output working directory (14128 bytes) |
| run_artifact | `development/verification/benchmark_method_selection/runs/A1_D10/result.json` | included path is under a run/output working directory (736 bytes) |
| run_artifact | `development/verification/benchmark_method_selection/runs/A1_D10/trace.npz` | included path is under a run/output working directory (855270 bytes) |
| run_artifact | `development/verification/benchmark_method_selection/runs/A2_D10/result.json` | included path is under a run/output working directory (739 bytes) |
| run_artifact | `development/verification/benchmark_method_selection/runs/A2_D10/trace.npz` | included path is under a run/output working directory (859073 bytes) |
| run_artifact | `development/verification/benchmark_method_selection/runs/A3_D10/fail.json` | included path is under a run/output working directory (391 bytes) |
| run_artifact | `development/verification/benchmark_method_selection/runs/A4_D10/result.json` | included path is under a run/output working directory (734 bytes) |
| run_artifact | `development/verification/benchmark_method_selection/runs/A4_D10/trace.npz` | included path is under a run/output working directory (860823 bytes) |
| run_artifact | `development/verification/benchmark_method_selection/runs/A5_D10/fail.json` | included path is under a run/output working directory (398 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i01_unknown_instruction.err` | included path is under a run/output working directory (172 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i01_unknown_instruction.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i02_unknown_argument.err` | included path is under a run/output working directory (99 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i02_unknown_argument.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i03_expression_not_executable.err` | included path is under a run/output working directory (85 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i03_expression_not_executable.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i04_relaxation_out_of_range.err` | included path is under a run/output working directory (81 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i04_relaxation_out_of_range.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i05_singular_moment_matrix.err` | included path is under a run/output working directory (63 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i05_singular_moment_matrix.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i06_equilibrium_loses_mass.err` | included path is under a run/output working directory (93 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i06_equilibrium_loses_mass.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i07_unsupported_boundary_mix.err` | included path is under a run/output working directory (207 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i07_unsupported_boundary_mix.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i08_three_dimensional_stencil.err` | included path is under a run/output working directory (75 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i08_three_dimensional_stencil.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i09_mach_guard.err` | included path is under a run/output working directory (60 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i09_mach_guard.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i10_missing_run_instruction.err` | included path is under a run/output working directory (47 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i10_missing_run_instruction.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i11_duplicate_instruction.err` | included path is under a run/output working directory (90 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i11_duplicate_instruction.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i12_steps_below_one.err` | included path is under a run/output working directory (54 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/i12_steps_below_one.out` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v01_static_uniform.err` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v01_static_uniform.out` | included path is under a run/output working directory (233 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v02_force_unit_momentum.err` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v02_force_unit_momentum.out` | included path is under a run/output working directory (271 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v03_tg_decay_32.err` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v03_tg_decay_32.out` | included path is under a run/output working directory (272 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v04_channel_poiseuille.err` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v04_channel_poiseuille.out` | included path is under a run/output working directory (276 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v05_lattice_invariants.err` | included path is under a run/output working directory (0 bytes) |
| run_artifact | `development/verification/instruction_dsl/dsl_shell_suite/artifacts/logs/v05_lattice_invariants.out` | included path is under a run/output working directory (231 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2_b50_d16/result.json` | included path is under a run/output working directory (7720 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2l_b100_d16/result.json` | included path is under a run/output working directory (7725 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2l_b25_d16/result.json` | included path is under a run/output working directory (7723 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2l_b50_d16_int4/result.json` | included path is under a run/output working directory (7714 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/r2/runs/r2l_b50_d16_kc_half/result.json` | included path is under a run/output working directory (7752 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/runs/e3_beta_50/result.json` | included path is under a run/output working directory (2954 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/runs/manifest.json` | included path is under a run/output working directory (1784 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/runs/proto_t1p5_m3/result.json` | included path is under a run/output working directory (3676 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/runs/proto_t3_m3/result.json` | included path is under a run/output working directory (3688 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/runs/proto_t8_m5/result.json` | included path is under a run/output working directory (3672 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/runs/rep_d12/result.json` | included path is under a run/output working directory (3703 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/runs/rep_d16/result.json` | included path is under a run/output working directory (3658 bytes) |
| run_artifact | `development/verification/mass_analogue_inventory_rounds/runs/rep_d8/result.json` | included path is under a run/output working directory (3644 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_closure_bench.txt` | included path is under a run/output working directory (1481 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_collapse_test.txt` | included path is under a run/output working directory (1939 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_entry_diagnosis.txt` | included path is under a run/output working directory (2585 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_entry_fix.txt` | included path is under a run/output working directory (2653 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_eos_cg_ok.txt` | included path is under a run/output working directory (3324 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_eos_coupling.txt` | included path is under a run/output working directory (3141 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_gas_relax.txt` | included path is under a run/output working directory (3226 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_gf_wallbc.txt` | included path is under a run/output working directory (2912 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_mh_bubble.txt` | included path is under a run/output working directory (3115 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_phi_fix_eos.txt` | included path is under a run/output working directory (4426 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_piston.txt` | included path is under a run/output working directory (2716 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_piston_ok.txt` | included path is under a run/output working directory (2988 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_piston_profile.txt` | included path is under a run/output working directory (2546 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_piston_pv.txt` | included path is under a run/output working directory (2813 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_verify3.txt` | included path is under a run/output working directory (2178 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_wallbc_round2.txt` | included path is under a run/output working directory (3207 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/SUMMARY_why_no_compress.txt` | included path is under a run/output working directory (2669 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/bench_hydro.json` | included path is under a run/output working directory (682 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/bench_hydro.png` | included path is under a run/output working directory (114175 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/bench_laplace.json` | included path is under a run/output working directory (442 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/bench_laplace.png` | included path is under a run/output working directory (54201 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/closure_bench.json` | included path is under a run/output working directory (193 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/closure_bench.png` | included path is under a run/output working directory (80231 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/cloud.png` | included path is under a run/output working directory (431474 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/cloud_early.png` | included path is under a run/output working directory (267339 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/collapse.json` | included path is under a run/output working directory (4342 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/collapse.png` | included path is under a run/output working directory (93620 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/curves.png` | included path is under a run/output working directory (91463 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/dambreak_120.json` | included path is under a run/output working directory (10122 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/dambreak_120.log` | included path is under a run/output working directory (424 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/dambreak_nx120_frames.png` | included path is under a run/output working directory (43314 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/droplet.json` | included path is under a run/output working directory (5535 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/droplet_frames.png` | included path is under a run/output working directory (46190 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/entry_bench.log` | included path is under a run/output working directory (6816 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/entry_bench2.log` | included path is under a run/output working directory (15807 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/entry_cloud.log` | included path is under a run/output working directory (3436 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/entry_cloud2.log` | included path is under a run/output working directory (3436 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/entry_gas.log` | included path is under a run/output working directory (1096 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/entry_gas2.log` | included path is under a run/output working directory (1089 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/laplace.json` | included path is under a run/output working directory (426 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/laplace_check.png` | included path is under a run/output working directory (90995 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/pg2_nx12_U060.log` | included path is under a run/output working directory (2012 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/pg2_nx6_U030.log` | included path is under a run/output working directory (2010 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/pg2_nx6_U060.log` | included path is under a run/output working directory (2010 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/piston.json` | included path is under a run/output working directory (3048 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/piston_cloud.json` | included path is under a run/output working directory (61 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/piston_cloud.png` | included path is under a run/output working directory (217475 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/piston_gf.json` | included path is under a run/output working directory (3163 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/piston_gf_nx12_U0.060.json` | included path is under a run/output working directory (3559 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/piston_gf_nx6_U0.030.json` | included path is under a run/output working directory (3522 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/piston_gf_nx6_U0.060.json` | included path is under a run/output working directory (3515 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/refactor_regression.png` | included path is under a run/output working directory (85754 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/slam1d.json` | included path is under a run/output working directory (1004 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/slam_slam.json` | included path is under a run/output working directory (222 bytes) |
| run_artifact | `development/verification/phase-field-entry/results/summary.txt` | included path is under a run/output working directory (4232 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_edm_R10.json` | included path is under a run/output working directory (2647 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_edm_R14.json` | included path is under a run/output working directory (2661 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_edm_R18.json` | included path is under a run/output working directory (2652 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_guo_R10.json` | included path is under a run/output working directory (2669 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_guo_R14.json` | included path is under a run/output working directory (2676 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/ref_guo_R18.json` | included path is under a run/output working directory (2667 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_edm_R10.json` | included path is under a run/output working directory (2652 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_edm_R14.json` | included path is under a run/output working directory (2651 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_edm_R18.json` | included path is under a run/output working directory (2661 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_guo_R10.json` | included path is under a run/output working directory (2675 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_guo_R14.json` | included path is under a run/output working directory (2677 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/repo_guo_R18.json` | included path is under a run/output working directory (2671 bytes) |
| run_artifact | `development/verification/pluggable-scmp-forcing/m29856/runs/results.json` | included path is under a run/output working directory (23772 bytes) |
| run_artifact | `docs/board_audit/m15271/logs/ra1000_ny32_rerun.json` | included path is under a run/output working directory (1677 bytes) |
| run_artifact | `docs/board_audit/m15271/logs/ra1000_ny64_rerun.json` | included path is under a run/output working directory (1742 bytes) |
| run_artifact | `docs/m35570/results/figures_index.json` | included path is under a run/output working directory (944 bytes) |
| run_artifact | `docs/m35570/results/isolation_table.json` | included path is under a run/output working directory (14575 bytes) |
| run_artifact | `docs/m35570/results/runs_meta.json` | included path is under a run/output working directory (5519 bytes) |
| run_artifact | `docs/m35570/results/scores_all.json` | included path is under a run/output working directory (46623 bytes) |
| run_artifact | `docs/m35570/results/scores_d40.json` | included path is under a run/output working directory (3863 bytes) |
| run_artifact | `docs/m35570/results/scores_d48.json` | included path is under a run/output working directory (3857 bytes) |
| run_artifact | `docs/m35570/results/scores_frozen.json` | included path is under a run/output working directory (15370 bytes) |
| run_artifact | `docs/m35570/results/scores_long.json` | included path is under a run/output working directory (4184 bytes) |
| run_artifact | `docs/m35570/results/scores_new.json` | included path is under a run/output working directory (3857 bytes) |
| run_artifact | `docs/m35570/results/scores_seed.json` | included path is under a run/output working directory (11629 bytes) |
| run_artifact | `docs/m35570/results/scores_tau.json` | included path is under a run/output working directory (3875 bytes) |
| run_artifact | `docs/m35570/runs/run_confirm_D40.json` | included path is under a run/output working directory (4760 bytes) |
| run_artifact | `docs/m35570/runs/run_local_field_D20.json` | included path is under a run/output working directory (4199 bytes) |
| run_artifact | `docs/m35570/runs/run_long_D40.json` | included path is under a run/output working directory (5070 bytes) |
| run_artifact | `docs/m35570/runs/run_repro_D28.json` | included path is under a run/output working directory (4671 bytes) |
| run_artifact | `docs/m35570/runs/run_res_D48.json` | included path is under a run/output working directory (4900 bytes) |
| run_artifact | `docs/m35570/runs/run_seed_D20_a001.json` | included path is under a run/output working directory (4374 bytes) |
| run_artifact | `docs/m35570/runs/run_seed_D20_a005.json` | included path is under a run/output working directory (4374 bytes) |
| run_artifact | `docs/m35570/runs/run_seed_D20_a020.json` | included path is under a run/output working directory (4390 bytes) |
| run_artifact | `docs/m35570/runs/run_tau_D40_u006.json` | included path is under a run/output working directory (4978 bytes) |
| snapshot_path | `development/audit/m21594/snapshot/artifacts/xval_two_component_sc_layered_poiseuille_edm/quick_validation_results.json` | included path is under a snapshot/checkout directory (3898 bytes) |
| snapshot_path | `development/audit/m21594/snapshot/docs/XVAL-LBM-TWO-COMPONENT-SC-LAYERED-POISEUILLE-EDM-STATUS.md` | included path is under a snapshot/checkout directory (6968 bytes) |
| snapshot_path | `development/audit/m21594/snapshot/docs/XVAL-LBM-TWO-COMPONENT-SC-LAYERED-POISEUILLE-EDM.md` | included path is under a snapshot/checkout directory (6837 bytes) |
| snapshot_path | `development/audit/m21594/snapshot/run_quick_validation.py` | included path is under a snapshot/checkout directory (6014 bytes) |
| snapshot_path | `development/audit/m21594/snapshot/src/tensorlbm/verification/layered_poiseuille/analytic.py` | included path is under a snapshot/checkout directory (10803 bytes) |
| snapshot_path | `development/audit/m21594/snapshot/src/tensorlbm/verification/layered_poiseuille/run_two_component_sc_validation.py` | included path is under a snapshot/checkout directory (12176 bytes) |
| snapshot_path | `development/audit/m21594/snapshot/src/tensorlbm/verification/layered_poiseuille/two_component_sc.py` | included path is under a snapshot/checkout directory (12941 bytes) |
| snapshot_path | `development/audit/m21594/snapshot/tests/test_two_component_sc_layered_poiseuille.py` | included path is under a snapshot/checkout directory (5924 bytes) |
