# X116 — T14 omitted-result closure and duplicate adjudication

## 1. Case and frozen reference

This audit closes the 67 primary-result-like C_T pointers that X65 reported as omitted from X02. The frozen main anchor is AFF-1 bare hull at Re_L=1.1647e7 and C_T=0.003142; only total C_T is considered. No new flow field is produced, so no field cloud is generated.

## 2. Method

The scope is the 19 files in `X65_x02_completeness_audit.json`. Each pointer is resolved independently from its source JSON, the source SHA-256 is recomputed, and the value is compared with the X65 snapshot only after extraction. Rows are classified as canonical run summaries, duplicate archive summaries, or subwindow diagnostics. Exact numeric duplicates are grouped without changing the source values. Stationarity applies the frozen protocol thresholds; missing diagnostics remain WITHHELD.

## 3. Results

| metric | value |
|---|---:|
| n_files | 19 |
| n_pointers | 67 |
| n_unique_run_units | 20 |
| n_run_summary_rows | 20 |
| n_duplicate_archive_summary_rows | 3 |
| n_subwindow_rows | 44 |
| n_cross_file_duplicate_groups | 3 |
| n_within_run_duplicate_groups | 14 |
| n_unique_numeric_values | 50 |
| n_x65_hash_matches | 19 |
| n_x65_value_matches | 67 |
| n_x02_covered_pointers | 0 |
| n_comparable_main_anchor_rows | 0 |
| n_stationary_unique_run_units | 0 |
| n_withheld_unique_run_units | 4 |
| n_not_stationary_unique_run_units | 16 |
| n_gate_eligible_rows | 0 |
| n_arithmetic_within_5pct | 0 |
| n_arithmetic_within_3pct | 0 |

### 3.1 Unique run units

| run unit | configuration | C_T | Re | steps | stationarity | comparable | rel_err vs 0.003142 (%) |
|---|---|---:|---:|---:|---|---|---:|
| amr_arm:matched_re120_u0.050 | bare_hull_AMR/matched_re120_u0.050/Re=120 | 1.43112154104 | 120 | 300 | 未定常 | false | 45448.1076078 |
| amr_arm:matched_re120_u0.060 | bare_hull_AMR/matched_re120_u0.060/Re=120 | 1.13024519321 | 120 | 300 | 未定常 | false | 35872.157645 |
| amr_arm:matched_re120_u0.070 | bare_hull_AMR/matched_re120_u0.070/Re=120 | 0.927870500645 | 120 | 300 | 未定常 | false | 29431.2062586 |
| amr_arm:matched_u_0.050 | bare_hull_AMR/matched_u_0.050/Re=1200 | 2.82851916635 | 1200 | 300 | 未定常 | false | 89922.8888081 |
| amr_arm:matched_u_0.065 | bare_hull_AMR/matched_u_0.065/Re=1200 | 1.99862921032 | 1200 | 300 | 未定常 | false | 63510.095809 |
| amr_arm:matched_u_0.080 | bare_hull_AMR/matched_u_0.080/Re=1200 | 1.52598858397 | 1200 | 300 | 未定常 | false | 48467.4278794 |
| amr_arm:replay_tau_0.50036 | bare_hull_AMR/replay_tau_0.50036/Re=23333.3 | 6.11809742846 | 23333.3333333 | 300 | 未定常 | false | 194619.841772 |
| amr_arm:replay_tau_1.00000 | bare_hull_AMR/replay_tau_1.00000/Re=16.8 | 0.91889547651 | 16.8 | 300 | 未定常 | false | 29145.5594051 |
| amr_arm:replay_tau_1.50000 | bare_hull_AMR/replay_tau_1.50000/Re=8.4 | 0.77235690589 | 8.4 | 300 | 未定常 | false | 24481.6965592 |
| amr_arm:replay_tau_4.00000 | bare_hull_AMR/replay_tau_4.00000/Re=2.4 | 0.459994675461 | 2.4 | 300 | 未定常 | false | 14540.1869975 |
| amr_resladder:L128 | bare_hull_AMR/resladder_L128/Re=31111.1 | 6.0607531834 | 31111.1111111 | 1200 | 未定常 | false | 192794.754405 |
| amr_resladder:L160 | bare_hull_AMR/resladder_L160/Re=38888.9 | 6.32820334709 | 38888.8888889 | 1200 | 未定常 | false | 201306.853822 |
| amr_resladder:L64 | bare_hull_AMR/resladder_L64/Re=15555.6 | 7.00812896455 | 15555.5555556 | 200 | 未定常 | false | 222946.752532 |
| amr_resladder:L96 | bare_hull_AMR/resladder_L96/Re=23333.3 | 5.17452975985 | 23333.3333333 | 800 | 未定常 | false | 164589.043916 |
| re1000:L80:mix50 | bare_hull/L80/mix50 | 0.0415133024944 | 1000 | 12000 | WITHHELD | false | 1221.23814431 |
| sail_e2:L112:mix50 | with_sail/L112/mix50 | 0.0444848717228 | 1000 | 16800 | WITHHELD | false | 1315.81386769 |
| sail_e2:L128:mix50 | with_sail/L128/mix50 | 0.045862176545 | 1000 | 19200 | WITHHELD | false | 1359.64915802 |
| sail_e2:L96:mix50 | with_sail/L96/mix50 | 0.0426486612928 | 1000 | 14400 | WITHHELD | false | 1257.37305197 |
| tau_ladder_L16:C | with_sail/L16/tau=0.6/Re=24 | 1.86264514923e-07 | 24 | 200 | 未定常 | false | -99.994071785 |
| tau_ladder_L16:E | with_sail/L16/tau=1/Re=4.8 | 1.86264514923e-07 | 4.8 | 200 | 未定常 | false | -99.994071785 |

### 3.2 Exact duplicate groups

| group | kind | C_T | rows | canonical |
|---|---|---:|---:|---|
| dup001 | cross_file_archive_duplicate | 0.0426486612928 | 2 | x116:001 |
| dup002 | cross_file_archive_duplicate | 0.0444848717228 | 2 | x116:002 |
| dup003 | cross_file_archive_duplicate | 0.045862176545 | 2 | x116:003 |
| dup004 | within_run_repeated_window | 1.43112154104 | 2 | x116:005 |
| dup005 | within_run_repeated_window | 1.13024519321 | 2 | x116:009 |
| dup006 | within_run_repeated_window | 0.927870500645 | 2 | x116:013 |
| dup007 | within_run_repeated_window | 2.82851916635 | 2 | x116:017 |
| dup008 | within_run_repeated_window | 1.99862921032 | 2 | x116:021 |
| dup009 | within_run_repeated_window | 1.52598858397 | 2 | x116:025 |
| dup010 | within_run_repeated_window | 6.11809742846 | 2 | x116:029 |
| dup011 | within_run_repeated_window | 0.91889547651 | 2 | x116:033 |
| dup012 | within_run_repeated_window | 0.77235690589 | 2 | x116:037 |
| dup013 | within_run_repeated_window | 0.459994675461 | 2 | x116:041 |
| dup014 | within_run_repeated_window | 6.0607531834 | 2 | x116:045 |
| dup015 | within_run_repeated_window | 6.32820334709 | 2 | x116:050 |
| dup016 | within_run_repeated_window | 7.00812896455 | 2 | x116:055 |
| dup017 | within_run_repeated_window | 5.17452975985 | 2 | x116:058 |

### 3.3 Source-file closure

| source | pointers | unique run units | X65 hash match |
|---|---:|---:|---|
| `benchmarks/anchors/evidence/suboff_w30/inputs/result.json` | 3 | 3 | true |
| `benchmarks/verified/suboff_re1000/result.json` | 1 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/matched_re120_u0.050/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/matched_re120_u0.060/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/matched_re120_u0.070/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/matched_u_0.050/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/matched_u_0.065/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/matched_u_0.080/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/replay_tau_0.50036/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/replay_tau_1.00000/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/replay_tau_1.50000/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_arms/replay_tau_4.00000/result.json` | 4 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_resladder_arms/L128/result.json` | 5 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_resladder_arms/L160/result.json` | 5 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_resladder_arms/L64/result.json` | 3 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/amr_resladder_arms/L96/result.json` | 5 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/result.json` | 3 | 3 | true |
| `benchmarks/verified/suboff_sail_resistance/tau_ladder_cpu_staging/tau_C/result_L16.json` | 1 | 1 | true |
| `benchmarks/verified/suboff_sail_resistance/tau_ladder_cpu_staging/tau_E/result_L16.json` | 1 | 1 | true |

## 4. Interpretation

The 67 pointers are not 67 independent simulations. They reduce to 20 unique run units. Three sail-tier summaries are serialized twice across two archives, and 44 rows are subwindow diagnostics. Four unique run units have incomplete protocol diagnostics and are WITHHELD; sixteen fail the two-flow-through warm-up requirement and are not stationary. No row is comparable to the frozen main anchor, so no main-anchor accuracy conclusion can be drawn from this omitted set.

## 5. Limitations and checks not run

- No solver step, remote job, GPU job, or new C_T computation was performed.
- Source force histories were not independently re-simulated or physically validated.
- X65 and X02 are used as scope and reference snapshots; their own semantics are not re-proved here.
- No second-model review has been performed; disposition is pending independent review.

## 6. Error decision

The closest arithmetic row is `x116:066` with C_T=1.86264514923e-07 and relative error -99.994071785% versus 0.003142. It is not comparable and not gate eligible. The explicit answer to whether any key C_T is below 3% is **no**; the arithmetic pass count is 0, and no omitted result is a valid main-anchor candidate.

## 7. Evidence index and reproduction

- `docs/suboff_accuracy/X116_omitted_result_closure.json`: machine-readable rows, source hashes, duplicate groups, and summary.
- `docs/suboff_accuracy/X116_omitted_result_closure.md`: this report.
- `docs/suboff_accuracy/X116_verification.json`: semantic check and 22-case mutation audit receipt.

```bash
python3 tools/suboff_accuracy/x116_omitted_results.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x116_test_omitted_results.py
```

**Disposition:** approve as a supplemental closure table only; do not use it to rank main-anchor accuracy. Pending independent review.
