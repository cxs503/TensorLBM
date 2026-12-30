# T09 strict-gate adversarial audit

- mutations: 6
- old-gate false accepts: 6
- strict-gate rejects: 6
- positive-control failures: 0

| mutation | old accepts | strict rejects | first strict failure |
|---|---:|---:|---|
| source_commit_unbound | True | True | source_files.src/tensorlbm/suboff_ad.py: commit/blob unavailable for 0000000000000000000000000000000000000000 |
| config_float_int_coercion | True | True | config.L: expected strict float, got int |
| baseline_bool_coercion | True | True | parameters.baseline.sail_scale: expected a finite float without coercion |
| archive_duplicate_keys | True | True | archive JSON: invalid or ambiguous (duplicate JSON key: ad_grads) |
| archive_symlink_escape | True | True | archive.path: resolved target escapes the repository root |
| archive_numeric_string | True | True | archive.ad_grads.r_over_l: expected a finite float without coercion |

The positive control is the committed T09 evidence file. Archive-isolation mutations disable only source verification; the CLI always enables it.

This audit protects evidence provenance and archive handling. It does not rerun the solver, detect coherent fabrication of every raw value, or establish SUBOFF engineering accuracy. Independent engineering verification remains required.
