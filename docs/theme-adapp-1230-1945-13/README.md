# Strict provenance audit of the L=120 sharded-AD scale ledger

## 1. Case and decision

The reviewed artifact is `docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json` with canonical SHA-256 `ee393644bf3fe4c4df931359776072bef06ee7f67ff09d89cc2f02cbe46078bc`. The decision is whether its source coverage, configuration, calibration payload, and derived scale-selection summary are bound strongly enough to support a SUBOFF AD confirmation-compute choice.

## 2. Method

The legacy verifier and the new strict gate were run independently on the same artifact. Twenty-four predeclared mutations cover omitted or unexpected hashes, unsafe source paths, source-list substitution, configuration drift, unknown keys, calibration arithmetic, flags, and case identity. Four serialization-only controls must remain accepted. The strict gate recomputes all derived sections from the fixed source set, pins the deterministic calibration fingerprint, and validates calibration ratios, saved-byte arithmetic, finite fields, and equality flags.

## 3. Results

| metric | value |
|---|---:|
| predeclared mutations | 24 |
| legacy false accepts | 24 |
| strict rejects | 24 |
| serialization controls accepted | 4/4 |
| unmodified artifact strict errors | 0 |
| audit decision | PASS |

### Mutation matrix

| mutation | legacy accepted | strict rejected | first strict error |
|---|---:|---:|---|
| omit_bf16_source_hash | True | True | source_sha256.tools/theme_adapp_1229_1559_63_bf16_vjp.py: missing |
| omit_all_source_hashes | True | True | source_sha256.docs/evidence/ad_shard1/runs_p1p.json: missing |
| add_unexpected_source_hash | True | True | source_sha256.README.md: unexpected key |
| path_traversal_source_hash | True | True | source_sha256.docs/../README.md: unexpected key |
| subset_l120_sources | True | True | config.l120_sources: list length mismatch |
| duplicate_l120_sources | True | True | config.l120_sources: list length mismatch |
| change_bf16_reference_tool | True | True | config.bf16_reference_tool: 'README.md' != 'tools/theme_adapp_1229_1559_63_bf16_vjp.py' |
| relax_gradient_limit_config | True | True | config.benchmark.gradient_relative_l2_limit: 1.0 != 0.001 |
| change_memory_caps | True | True | config.memory_caps_gib_per_rank[0]: 1.0 != 6.0 |
| change_extrapolation_windows | True | True | config.extrapolation_windows[0]: 10 != 20 |
| change_task_key | True | True | task_key: mismatch |
| change_record_count | True | True | l120_record_count: expected 20 |
| add_record_extra_field | True | True | l120_records[0].unexpected: unexpected key |
| add_group_extra_field | True | True | l120_groups[0].unexpected: unexpected key |
| add_summary_extra_field | True | True | calibration_summary.unexpected: unexpected key |
| add_top_level_extra_field | True | True | result.unexpected: unexpected key |
| zero_gradient_error | True | True | bf16_calibration: stable-field fingerprint mismatch |
| false_forward_flag | True | True | bf16_calibration[0].forward_bitwise_equal: expected true |
| alter_saved_bytes | True | True | bf16_calibration: stable-field fingerprint mismatch |
| inconsistent_timing_ratio | True | True | bf16_calibration[0].backward_time_ratio: 2.279174666463506 != 1.139587333231753 |
| mismatched_loss_flag | True | True | bf16_calibration[0]: loss values differ while equality flag is true |
| reorder_calibration_cases | True | True | bf16_calibration[0].shape[0]: 8 != 6 |
| duplicate_calibration_case | True | True | bf16_calibration[3].shape[0]: 6 != 8 |
| change_calibration_shape | True | True | bf16_calibration[0].shape[2]: 7 != 6 |

### Controls

| control | legacy accepted | strict accepted |
|---|---:|---:|
| original | True | True |
| json_roundtrip | True | True |
| reversed_top_level_keys | True | True |
| reversed_hash_and_backend_keys | True | True |

## 4. Calibration replay

Cases replayed: **4**. Stable-field replay: **True**. Maximum replayed gradient relative L2: **0.000142665647**. Timing fields are intentionally excluded from deterministic replay comparison.

## 5. Limitations

This gate proves internal and source-file consistency for schema v1; it does not prove that archived performance measurements are experimentally accurate. A coordinated change to both source data and artifact is a new evidence revision and requires independent review. No physical field is produced by this provenance audit, so no field cloud map is applicable; the acceptance matrix is the relevant figure.

## 6. Error decision

The predeclared gate decision is **PASS**: legacy false accepts 24/24, strict rejects 24/24, controls 4/4. The archived maximum gradient relative L2 is a numerical calibration error, not a SUBOFF engineering accuracy result; no claim is made that it is below 3% for an engineering coefficient.

## 7. Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1945-13_scale_ledger_gate.py --check
PYTHONPATH=src python3 tools/theme-adapp-1230-1945-13_scale_ledger_gate.py --audit --rerun-calibration
PYTHONPATH=src pytest -q tests/test_theme-adapp-1230-1945-13_scale_ledger_gate.py
```

Independent engineering verification remains pending.
