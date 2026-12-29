# X103 — SP0 inventory semantic and scope adversarial audit

**Headline — DONE —** 16/16 solver-summary fields mismatch, 7 duplicate candidate rows, 39 files enter through an undeclared scope pattern.

Status: **request changes before SP0 inventory is consumed as an automated run table**. Independent review is pending.

## 1. Scope and baseline

The saved SP0 inventory contains 317 files at source commit `57007604ee42`. The audit binds every saved path, size and SHA-256 to that snapshot, reconstructs the file set from the implementation, and compares the four registered solver-run summaries with `benchmarks/LBM-SUBOFF-BENCH/results.json`.

No solver step, force evaluation, stationarity calculation, remote job, or physical-accuracy claim is made.

## 2. Method

1. Read the snapshot's `sp0_inventory.py` and extract the literal `_asset_paths` pattern list with AST parsing.
2. Expand those patterns over the snapshot tree, add the three named documentation diffs, and compare the reconstructed set with the saved inventory.
3. Stream all saved blobs through one `git cat-file --batch` process and recompute size and SHA-256.
4. Compare `C_T`, `C_T_ref`, `rel_err`, and `ci95_pct` for every solver-run record with the aggregated `results.json` values and exact JSON pointers.
5. Flatten all `run_candidates`, canonicalize by `run_id`, and detect duplicate or conflicting rows.

## 3. Source binding and scope reconstruction

| check | result |
|---|---:|
| saved records | 317 |
| SHA-256 matches | 317/317 |
| size matches | 317/317 |
| reconstructed snapshot files | 317 |
| missing / extra paths | 0 / 0 |
| undeclared implemented patterns | 1 |
| files from undeclared patterns | 39 |

The undeclared pattern is `benchmarks/suboff_*/**/*`. It is active in the implementation but absent from `scope.patterns`; therefore the declared scope cannot reproduce the saved 317-file set.

## 4. Solver-summary semantic mismatches

| run | field | inventory value | inventory pointer | authoritative value | authoritative pointer | relative difference |
|---|---|---:|---|---:|---|---:|
| `S0-A1-G0` | `C_T` | 0.11180782894106057 | `/result/Ct_cv` | 0.09302989085006451 | `/solver_runs/3/Ct_sim_primary` | +20.184844% |
| `S0-A1-G0` | `C_T_ref` | 0.003667 | `/result/ct_reference` | 0.0031420662705313055 | `/solver_runs/3/CT_ref_S0` | +16.706641% |
| `S0-A1-G0` | `rel_err` | 2949.0272413706184 | `/result/reference_error_pct` | 2860.787037580009 | `/solver_runs/3/err_pct_M1` | +3.084473% |
| `S0-A1-G0` | `ci95_pct` | 53.385749982662304 | `/result/drag_stationarity/confidence95_half_width_pct` | 58.18318335215942 | `/solver_runs/3/stationarity_post_warmup/confidence95_half_width_pct` | -8.245395% |
| `S0-A1` | `C_T` | 0.07815020425913304 | `/result/Ct_cv` | 0.08798992992151564 | `/solver_runs/0/Ct_sim_primary` | -11.182786% |
| `S0-A1` | `C_T_ref` | 0.003667 | `/result/ct_reference` | 0.0031420662705313055 | `/solver_runs/0/CT_ref_S0` | +16.706641% |
| `S0-A1` | `rel_err` | 2031.1754638432787 | `/result/reference_error_pct` | 2700.3842804574915 | `/solver_runs/0/err_pct_M1` | -24.781985% |
| `S0-A1` | `ci95_pct` | 116.60415644082596 | `/result/drag_stationarity/confidence95_half_width_pct` | 32.600038588372186 | `/solver_runs/0/stationarity_post_warmup/confidence95_half_width_pct` | +257.681038% |
| `S0-A3` | `C_T` | 0.07492496150260548 | `/result/Ct_cv` | 0.08563190567904623 | `/solver_runs/1/Ct_sim_primary` | -12.503452% |
| `S0-A3` | `C_T_ref` | 0.003667 | `/result/ct_reference` | 0.002991973287928694 | `/solver_runs/1/CT_ref_S0` | +22.561255% |
| `S0-A3` | `rel_err` | 1943.2222934989222 | `/result/reference_error_pct` | 2762.0544850628708 | `/solver_runs/1/err_pct_M1` | -29.645765% |
| `S0-A3` | `ci95_pct` | 56.96590812921455 | `/result/drag_stationarity/confidence95_half_width_pct` | 37.51353103573921 | `/solver_runs/1/stationarity_post_warmup/confidence95_half_width_pct` | +51.854295% |
| `S0-A5` | `C_T` | 0.035875263147258175 | `/result/Ct_cv` | 0.0657192001533202 | `/solver_runs/2/Ct_sim_primary` | -45.411291% |
| `S0-A5` | `C_T_ref` | 0.003667 | `/result/ct_reference` | 0.002839277854784622 | `/solver_runs/2/CT_ref_S0` | +29.152559% |
| `S0-A5` | `rel_err` | 2506.030465213586 | `/result/reference_error_pct` | 2214.6449031951274 | `/solver_runs/2/err_pct_M1` | +13.157214% |
| `S0-A5` | `ci95_pct` | 4.68392158265127 | `/result/drag_stationarity/confidence95_half_width_pct` | 62.05008688704472 | `/solver_runs/2/stationarity_post_warmup/confidence95_half_width_pct` | -92.451386% |

All 4/4 solver records mismatch on all four fields. Each inventory value is byte-for-byte the legacy `/result` field named by its provenance pointer; the defect is semantic selection, not a stale hash or a transcription error in this audit.

## 5. Candidate duplication and conflict

The inventory contains 11 candidate rows but only 4 unique `run_id` values, giving 7 duplicate rows. 4 candidate rows contradict the authoritative present fields, while 7 match. Conflicting duplicate groups: `S0-A1`, `S0-A1-G0`, `S0-A3`, `S0-A5`.

| run_id | candidate rows |
|---|---:|
| `S0-A1` | 3 |
| `S0-A1-G0` | 2 |
| `S0-A3` | 3 |
| `S0-A5` | 3 |

## 6. Severity-ranked findings and disposition

1. **High — solver-run records select legacy whole-series and non-primary reference fields.** The inventory's `C_T`, `C_T_ref`, `rel_err`, and `ci95_pct` disagree with the aggregated post-warmup primary values in 16/16 comparisons. A consumer that ranks or gates on these records can reverse the intended meaning of the benchmark.
2. **Medium — candidate rows are not unique.** Eleven rows represent four runs; four groups contain conflicting numeric signatures. Flattening `run_candidates` without canonicalization double-counts evidence and can mix legacy and authoritative values.
3. **Medium — declared scope is not reproducible.** Thirty-nine files enter through an implemented but undeclared glob. Hash binding passes, but scope metadata alone cannot reconstruct the inventory.

**Disposition: request changes.** Keep SP0 inventory as a provenance index only until solver summaries are taken from the authoritative aggregation, candidates are deduplicated by `run_id`, and the active pattern is declared. The SP0 analysis report itself reads `results.json` directly; this audit does not show that its published main-anchor numbers are wrong.

## 7. Reproduction and limits

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x103_sp0_inventory_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x103_test_sp0_inventory_audit.py
```

The strict report comparator ignores only `generated_utc`; key order is normalized, while missing keys, extra keys, type changes, numeric changes, and list changes fail closed. The audit is bound to one saved snapshot and does not claim that later inventory snapshots have the same counts.

## 8. Adversarial-review deliverables

- **Independence limitations:** the same executor built the auditor and its tests; no second reviewer or independent physical model was available. The authoritative values are the saved aggregation, not a new experiment.
- **Scope and checks performed:** 317 snapshot hash/size bindings, exact scope reconstruction, 16 field comparisons with JSON pointers, 11 candidate-row canonicalization, 44 predeclared evidence mutations, legal timestamp/key-order controls, and CLI `--check`.
- **Checks not run (unknown, not passed):** no solver step, no force or C_T computation, no stationarity re-analysis, no remote job, no later-snapshot audit, and no physical-accuracy assessment.
- **Overstated claims avoided:** the audit does not claim that SP0's published main-anchor analysis is wrong; it shows that the inventory's solver-run records and candidate table are unsafe for automated ranking or gating.
- **Disposition:** request changes to the inventory semantics and scope metadata; pending independent review.
