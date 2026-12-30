# X209 adversarial audit of the X206 H5-r2 strict gate

Generated: 2026-12-30T16:17:56.599037+00:00

**Status: pending independent review. No engineering-acceptance claim.**

## 1. Scope and method

Frozen X206 commit: `5f24d0f4d4ec7c7ca621c110d53a6822436d2e60`.
Gate SHA256: `50943e3770376e1ded58d9c8dd4c8954c9481d0f55f4f59fa0a0311ebe81f57e`; snapshot SHA256: `3e4bf331d304c39f3fff6c04f0ed6c56c70cc2f0ff2a87c1cf87bebe90712e3a`.
The audit executes the frozen X206 gate on six archived Re=1e3 stair/BFL artifacts, recomputes stationarity from raw samples, and applies 12 predeclared single-concept mutations plus seven legal controls. A synthetic in-memory identity-normalized control isolates the two already-known X206 baseline pair defects; it is not a repair of archived evidence.

## 2. Canonical and archive replay

Canonical numeric control accepted by X209: `True`.
Identity-normalized full control accepted by X209: `True`.
Raw-sample stationarity recomputation: `6/6` rows; maximum relative difference `0.000e+00`.

| Run | L | Wall | Samples | Blocks | Max relative difference | Recomputed stationary |
|---|---:|---|---:|---:|---:|:---:|
| sah5r2_re1e3_L060_bfl | 60 | bfl | 1249 | 8 | 0.000e+00 | True |
| sah5r2_re1e3_L060_stair | 60 | stair | 1249 | 8 | 0.000e+00 | True |
| sah5r2_re1e3_L090_bfl | 90 | bfl | 1873 | 8 | 0.000e+00 | True |
| sah5r2_re1e3_L090_stair | 90 | stair | 1873 | 8 | 0.000e+00 | True |
| sah5r2_re1e3_L120_bfl | 120 | bfl | 2497 | 8 | 0.000e+00 | True |
| sah5r2_re1e3_L120_stair | 120 | stair | 2497 | 8 | 0.000e+00 | True |

## 3. Mutation matrix

| ID | Single-concept mutation | X206 accepted | X209 accepted | X209 additional reasons | Probe |
|---|---|:---:|:---:|---|---|
| M01 | raw L60 stair sample history replaced by a same-mean linear ramp | True | False | sah5r2_re1e3_L060_stair:force_sample_std, sah5r2_re1e3_L060_stair:stationarity_block_means, sah5r2_re1e3_L060_stair:stationarity_ci_alias, sah5r2_re1e3_L060_stair:stationarity_confidence95_half_width_pct, sah5r2_re1e3_L060_stair:stationarity_half_alias, sah5r2_re1e3_L060_stair:stationarity_half_mean_drift_pct, sah5r2_re1e3_L060_stair:stationarity_linear_trend_pct, sah5r2_re1e3_L060_stair:stationarity_mean, sah5r2_re1e3_L060_stair:stationarity_relative_range_pct, sah5r2_re1e3_L060_stair:stationarity_standard_error_pct, sah5r2_re1e3_L060_stair:stationarity_stationary | `{"confidence95_half_width_pct": 10.242391808694688, "half_mean_drift_pct": 20.003205641929792, "linear_trend_pct": 35.00560987337714, "stationary": false}` |
| M02 | L90 stair sample Fx values rotated without changing Ct | True | False | sah5r2_re1e3_L090_stair:force_row_normalization | `{"max_abs_row_residual": 8.331472621905811e-05}` |
| M03 | L120 BFL force sample standard deviation set to zero | True | False | sah5r2_re1e3_L120_bfl:force_sample_std | `{"recomputed_std": 2.4699934513185445e-05, "stored_std": 0.0}` |
| M04 | L60 BFL cells_total incremented without changing grid shape | True | False | sah5r2_re1e3_L060_bfl:cells_total_product | `{"cells_total": 432181, "grid_product": 432180}` |
| M05 | L90 BFL nx incremented without changing domain metadata | True | False | sah5r2_re1e3_L090_bfl:cells_total_product, sah5r2_re1e3_L090_bfl:domain_lengths_grid | `{"domain_x": 270, "nx": 271}` |
| M06 | L120 stair thread count set to zero | True | False | sah5r2_re1e3_L120_stair:threads_positive | `{"threads": 0}` |
| M07 | both L90 domain x lengths incremented without changing nx | True | False | sah5r2_re1e3_L090_bfl:domain_lengths_grid, sah5r2_re1e3_L090_stair:domain_lengths_grid | `{"domain_x": 271, "nx": 270}` |
| M08 | both L120 half-domain flags cleared while half-domain geometry remains | True | False | sah5r2_re1e3_L120_bfl:full_domain_center, sah5r2_re1e3_L120_bfl:full_domain_scaling, sah5r2_re1e3_L120_stair:full_domain_center, sah5r2_re1e3_L120_stair:full_domain_scaling | `{"domain_scaling": [3.0, 0.8, 0.4], "half_domain_symmetry": false, "hull_center": [144.0, 48.0, 0.0], "physical_domain_scaling": [3.0, 0.8, 0.8]}` |
| M09 | both L60 expected stationarity block counts set to 999 | True | False | sah5r2_re1e3_L060_bfl:expected_block_count, sah5r2_re1e3_L060_stair:expected_block_count | `{"actual_blocks": 8, "expected_blocks": 999}` |
| M10 | both L60 sample flow-through summaries incremented by one | True | False | sah5r2_re1e3_L060_bfl:sample_flowthrough_identity, sah5r2_re1e3_L060_stair:sample_flowthrough_identity | `{"computed_flowthroughs": 8.006565233061911, "stored_flowthroughs": 9.006565233061911}` |
| M11 | both L60 voxel Cb relative-difference summaries set to zero | True | False | sah5r2_re1e3_L060_bfl:voxel_cb_difference_identity, sah5r2_re1e3_L060_stair:voxel_cb_difference_identity | `{"computed_difference_pct": 2.414365821519048, "stored_difference_pct": 0.0}` |
| M12 | L90 BFL stationarity block count set to seven | False | False | sah5r2_re1e3_L090_bfl:stationarity_block_count | `{"block_count": 7}` |

## 4. Legal controls

| ID | Control | Pair identity required | X206 accepted | X209 accepted |
|---|---|:---:|:---:|:---:|
| C01 | canonical numeric control | False | True | True |
| C02 | identity-normalized canonical full control | True | True | True |
| C03 | reversed run order | True | True | True |
| C04 | harmless top-level metadata | True | True | True |
| C05 | timestamp metadata changed | True | True | True |
| C06 | wall-time metadata changed | True | True | True |
| C07 | extra smoke run ignored | True | True | True |

## 5. Findings

- **X209-F1 HIGH (confirmed)** — M01 is accepted by X206 although the raw ramp recomputes half drift=20.0032056%, trend=35.0056099%, CI95=10.2423918% and stationary=False. Remediation: Recompute block means, half drift, trend, standard error, and Student-t interval from raw samples; bind every stationarity summary field to that recomputation.
- **X209-F2 HIGH (confirmed)** — M02 is accepted by X206 with max row-level |Ct-Fx/denominator|=8.33147262e-05; only the two sample means are checked. Remediation: Check Ct = Fx / normalization_denominator for every sample row in addition to the mean identities.
- **X209-F3 HIGH (confirmed)** — M03 is accepted by X206 after C_T_sample_std is set to zero while the raw sample standard deviation is nonzero. Remediation: Recompute C_T_sample_std with ddof=1 from raw Ct samples and require agreement.
- **X209-F4 HIGH (confirmed)** — M04, M05, and M07 are accepted by X206 although cells_total, nx, and domain_lengths_lat are mutually inconsistent. Remediation: Require positive integer grid dimensions, cells_total=nx*ny*nz, and domain_lengths_lat=[nx,ny,nz].
- **X209-F5 MEDIUM (confirmed)** — M08-M11 are accepted by X206 although half-domain semantics, expected block count, sample flow-through summary, and voxel-Cb difference summary contradict their source fields. Remediation: Recompute flow-through ratios, block counts, Cb relative differences, and half-domain scaling/center identities from primitive fields.
- **X209-F6 INFO (confirmed)** — M12 is rejected by both gates, so the X206 gate is not universally fail-open. Remediation: Retain the existing block-count lower bound while adding the missing raw-data bindings.

## 6. Verification and limits

X206 false accepts: `11/12`; X209 false accepts: `0/12`; X209 legal controls accepted: `7/7`.
Disposition: **REQUEST_CHANGES to X206 before H5-r2 output is reused in SP1; X209 companion gate is pending independent review**.
No solver steps, remote jobs, field data, high-Re pair, or experimental reference were used. `<3%` versus experiment is not evaluated. Different-model independent review is not run.
