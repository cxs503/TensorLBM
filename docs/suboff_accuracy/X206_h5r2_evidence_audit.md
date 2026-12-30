# X206 H5-r2 evidence-chain audit

Generated: 2026-12-30T16:24:42.234239+00:00

**Status: pending independent review. No engineering-acceptance claim.**

## 1. Scope and method

Frozen target commit: `0739176febaee985fd10dab7b8564eac796d4ead`.
Frozen analyzer SHA256: `9d7ffa76f62ada02ee983eb8b09445628722d5e5c32906d904ecfc30aef761bb`.
The audit programmatically extracted six valid Re=1e3 stair/BFL artifacts, executed the legacy loader/pair/fit functions, independently recomputed Delta and the log-log fit, and applied a fail-closed evidence gate to 20 predeclared single-concept mutations and six legal controls.

## 2. Canonical replay

| L | C_T stair | C_T BFL | Delta (%) | Signed stair-BFL (%) | Both stationary |
|---:|---:|---:|---:|---:|:---:|
| 60 | 0.0778414452431461 | 0.0776920045093384 | 0.19235021 | 0.19235021 | True |
| 90 | 0.0775754201687698 | 0.0760897522428768 | 1.95252039 | 1.95252039 | True |
| 120 | 0.0749811399455082 | 0.0755342770192368 | 0.732299422 | -0.732299422 | True |

Independent free slope: `2.17726402075489`; 95% interval: `[-30.0151478837839, 34.36967592529369]`; R-squared: `0.424781563630094`.
Maximum relative difference from the frozen H5-r2 fit: `1.428e-15` at `slope`.
Canonical numeric/stationarity gate accepted: `True`; canonical provenance/configuration pair gate accepted: `False`.
Canonical pair-identity defects: `['pair_parameter_identity:L60:backend', 'pair_source_commit:L120']`.

## 3. Mutation and control matrix

| ID | Single-concept mutation | Legacy accepted | Strict accepted | Mutation-specific strict reasons |
|---|---|:---:|:---:|---|
| M01 | stair L60 marked nonstationary | True | False | sah5r2_re1e3_L060_stair:insufficient_stationarity_samples, sah5r2_re1e3_L060_stair:not_stationary, sah5r2_re1e3_L060_stair:stationarity_blocks_lt_8, sah5r2_re1e3_L060_stair:stationarity_confidence95_half_width_pct |
| M02 | BFL L90 marked nonstationary/nonfinite | True | False | sah5r2_re1e3_L090_bfl:not_stationary, sah5r2_re1e3_L090_bfl:stationarity_confidence95_half_width_pct, sah5r2_re1e3_L090_bfl:stationarity_nonfinite |
| M03 | stair L120 partial wall-budget completion | True | False | sah5r2_re1e3_L120_stair:incomplete_steps, sah5r2_re1e3_L120_stair:not_completed, sah5r2_re1e3_L120_stair:status_not_ok |
| M04 | BFL L60 source commit mismatch | True | False | pair_source_commit:L60, sah5r2_re1e3_L060_bfl:source_commit |
| M05 | stair L90 runner hash mismatch | True | False | pair_runner_sha256:L90, sah5r2_re1e3_L090_stair:runner_sha256 |
| M06 | BFL L120 geometry/Cb mismatch | True | False | pair_geometry_geometry_validation:L120, pair_geometry_voxel_cb_relative_difference_pct:L120, pair_geometry_voxel_prismatic_coefficient:L120, sah5r2_re1e3_L120_bfl:geometry_voxel_cb_within_3pct, sah5r2_re1e3_L120_bfl:voxel_cb_gt_3pct |
| M07 | BFL L60 domain-length mismatch | True | False | pair_parameter_identity:L60:domain_lengths_lat |
| M08 | stair L90 backend mismatch | True | False | pair_parameter_identity:L90:backend |
| M09 | stair L120 nonfinite C_T | True | False | pair_C_T:L120, paired_point_count, sah5r2_re1e3_L120_stair:C_T_not_finite_positive, sah5r2_re1e3_L120_stair:C_T_not_sample_mean, sah5r2_re1e3_L120_stair:force_sample_mean, sah5r2_re1e3_L120_stair:stationarity_mean |
| M10 | BFL L120 negative C_T | True | False | sah5r2_re1e3_L120_bfl:C_T_not_finite_positive, sah5r2_re1e3_L120_bfl:C_T_not_sample_mean, sah5r2_re1e3_L120_bfl:force_sample_mean, sah5r2_re1e3_L120_bfl:stationarity_mean |
| M11 | duplicate L60 stair configuration | True | False | active_run_count_7, duplicate_config:(1000.0, 0.1, 60.0, 'stair'), pair_cardinality:L60, paired_point_count, run_id_set, sah5r2_re1e3_L060_stair_duplicate:C_T_not_sample_mean, sah5r2_re1e3_L060_stair_duplicate:force_sample_mean, sah5r2_re1e3_L060_stair_duplicate:stationarity_mean |
| M12 | all source commits rebound | True | False | sah5r2_re1e3_L060_bfl:source_commit, sah5r2_re1e3_L060_stair:source_commit, sah5r2_re1e3_L090_bfl:source_commit, sah5r2_re1e3_L090_stair:source_commit, sah5r2_re1e3_L120_bfl:source_commit, sah5r2_re1e3_L120_stair:source_commit |
| M13 | stair L60 normalization semantics changed | True | False | sah5r2_re1e3_L060_stair:ct_normalization |
| M14 | BFL L90 only seven stationarity blocks | True | False | sah5r2_re1e3_L090_bfl:stationarity_blocks_lt_8 |
| M15 | stair L120 warmup below two flow-throughs | True | False | sah5r2_re1e3_L120_stair:warmup_lt_2_ftt |
| M16 | BFL L60 sampling below five flow-throughs | True | False | sah5r2_re1e3_L060_bfl:sample_count, sah5r2_re1e3_L060_bfl:sample_lt_5_ftt |
| M17 | stair L90 force denominator changed | True | False | pair_force_normalization_denominator:L90, sah5r2_re1e3_L090_stair:force_sample_mean, sah5r2_re1e3_L090_stair:normalization_denominator |
| M18 | BFL L120 C_T differs from sample mean | True | False | sah5r2_re1e3_L120_bfl:C_T_not_sample_mean, sah5r2_re1e3_L120_bfl:force_sample_mean, sah5r2_re1e3_L120_bfl:stationarity_mean |
| M19 | stair L120 half-domain flag changed | True | False | pair_parameter_identity:L120:half_domain_symmetry |
| M20 | BFL L90 lattice changed | True | False | pair_parameter_identity:L90:lattice, sah5r2_re1e3_L090_bfl:lattice |

Canonical baseline identity defects are omitted from the mutation-specific column; every mutation is rejected by the full gate.

| ID | Legal control | Legacy accepted | Numeric gate accepted |
|---|---|:---:|:---:|
| C01 | canonical | True | True |
| C02 | reversed run/file order | True | True |
| C03 | harmless top-level metadata | True | True |
| C04 | timestamp metadata changed | True | True |
| C05 | wall-time metadata changed | True | True |
| C06 | extra smoke run ignored | True | True |

Legal controls exercise the numeric/stationarity gate only; they do not clear the two canonical provenance/configuration defects.

## 4. Findings

- **X206-F1 HIGH (confirmed)** — M01-M03 and M14-M16 are accepted although stationarity, completion, warmup, or sampling evidence is invalid. Remediation: Require completed status and independently check the frozen stationarity/warmup/sampling contract before pairing.
- **X206-F2 HIGH (confirmed)** — Canonical itself has L60 backend and L120 source-commit pair mismatches; M04-M08, M12, and M19-M20 are also accepted despite source, runner, geometry, domain, backend, half-domain, or lattice mismatches. Remediation: Bind each pair to source commit, runner hash, geometry fingerprint, domain, backend, and numerical configuration.
- **X206-F3 HIGH (confirmed)** — M09-M10, M13, and M17-M18 are accepted despite nonfinite/negative C_T, changed normalization, or sample-mean inconsistency. Remediation: Require finite positive total force, exact normalization semantics, denominator identity, and sample-mean consistency.
- **X206-F4 MEDIUM (confirmed)** — M11 is accepted because the first duplicate configuration silently wins. Remediation: Reject duplicate run IDs and duplicate numerical configurations before pairing.
- **X206-F5 MEDIUM (confirmed)** — Canonical Delta is non-monotonic; free slope is positive and its interval spans -1, so an O(1/L) law is not supported. Remediation: Keep the measured Re=1e3 threshold result separate from decay-law, high-Re, and experimental-accuracy claims.

## 5. Inference boundary

Measured Delta values: `[0.1923502099753071, 1.952520388226234, 0.7322994216092522]` percent.
Monotonic decay observed: `False`; slope interval includes -1: `True`.
The Re=1e3 paired threshold is met at L=60, but the three Delta values are non-monotonic and the free slope is positive with a 95% interval spanning -1. This does not support an O(1/L) decay law; it also does not establish high-Re or experimental accuracy.

## 6. Verification and limits

Source hashes verified: `True`; legacy mutation false accepts: `20/20`; strict mutation false accepts: `0/20`; strict legal controls accepted: `6/6`.
Disposition: **REQUEST_CHANGES before H5-r2 analysis output is reused in SP1**.
No solver steps, remote jobs, field data, high-Re pair, or experimental reference were used. `<3%` versus experiment is not evaluated. Different-model independent review is not run.
