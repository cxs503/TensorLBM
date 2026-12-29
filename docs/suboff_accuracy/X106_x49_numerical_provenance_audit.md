# X106 — independent X49 numerical and provenance audit

## 1. Case and contract

The frozen LBM-SUBOFF-BENCH candidate contains three primary bare-hull anchors and one coarse-grid diagnostic. The audit recomputes post-warmup total C_T and the three protocol stationarity items from the four raw `ct_time_series` artifacts. G1/G2 remain inherited gates; no solver step is run.

## 2. Method

An independent implementation uses strict JSON parsing, `math.fsum` aggregation, direct split-half/trend/block-CI formulas, payload-hash verification, exact run-role binding, and source hashes for the updater, stationarity implementation, reference transcription, raw artifacts, and candidate files. A 20-case mutation matrix invokes the real X49 check mode and compares the mutated tree with the sealed baseline evidence.

## 3. Results

| quantity | value |
|---|---:|
| runs independently recomputed | 4 |
| max C_T relative difference | 1.152e-15 |
| max stationarity relative difference | 1.419e-14 |
| primary stationary | 0/3 |
| numerical M1 passes | 0/3 |
| overall with S1 | FAIL |
| X49 silent accepts | 7/20 |
| X106 rejections | 20/20 |

### Per-run independent values

| run | role | C_T | reference | error (%) | stationary | half drift (%) | trend (%) | CI95 FTT (%) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| S0-A1 | primary | 0.0879899299215 | 0.00314206627053 | 2700.384280 | False | 22.365572 | 15.392834 | null |
| S0-A3 | primary | 0.085631905679 | 0.00299197328793 | 2762.054485 | False | 25.006904 | 183.183006 | null |
| S0-A5 | primary | 0.0657192001533 | 0.00283927785478 | 2214.644903 | False | 90.822581 | 261.432631 | null |
| S0-A1-G0 | diagnostic | 0.0930298908501 | 0.00314206627053 | 2860.787038 | False | 18.535988 | 80.693950 | null |

## 4. Findings

- **medium — F00_audit_hash_convention**: X49 audit payload_sha256 hashes a pre-overwrite body containing a nested payload_sha256 object; standard final-body verification fails. Evidence: `{"standard_final_body_hash":"994c13d2bd91f103e30eb8c8ee5077ff8cc4d380f19015ede02c40b7e2ab2450","standard_verification_pass":false,"stored":"d32226878e4c8c4b164bc821d5b3e3282f3b894e9d2df88f22c85b9b7f0f3a91","x49_preoverwrite_body_hash":"d32226878e4c8c4b164bc821d5b3e3282f3b894e9d2df88f22c85b9b7f0f3a91"}`.
- **high — F01_provenance_gap**: X49 source_files omits the updater, stationarity implementation, and reference transcription source hashes. Evidence: `{"omitted_tool_sources":["src/tensorlbm/suboff_reference_data.py","tools/suboff_accuracy/x06_stationarity.py","tools/suboff_accuracy/x46_bench_stationarity.py","tools/suboff_accuracy/x49_bench_update.py"]}`.
- **medium — F02_blocking_scope**: The blocking message includes diagnostic runs although S1 is defined over primary anchors only. Evidence: `{"diagnostic_in_blocking":["S0-A1-G0"],"primary_not_stationary":["S0-A1","S0-A3","S0-A5"]}`.
- **low — F03_strict_scope**: The strict-3pct per_anchor object includes a diagnostic run without a separate primary/all-runs scope label. Evidence: `{"diagnostic_in_strict_scope":["S0-A1-G0"]}`.

## 5. Mutation evidence

| mutation | predicted X49 silent | X49 rc | X49 silent | X106 reject |
|---|---|---:|---:|---:|
| M01_x49_comment | True | 0 | True | True |
| M02_x49_unused_constant | True | 0 | True | True |
| M03_x46_comment | True | 0 | True | True |
| M04_reference_comment | True | 0 | True | True |
| M05_reference_unused_aff8 | True | 0 | True | True |
| M06_extra_candidate | True | 0 | True | True |
| M07_results_ct_tamper | False | 1 | False | True |
| M08_verdict_overall_tamper | False | 1 | False | True |
| M09_audit_source_hash_tamper | False | 1 | False | True |
| M10_stationarity_tamper | False | 1 | False | True |
| M11_role_tamper | False | 1 | False | True |
| M12_raw_series_tamper | False | 2 | False | True |
| M13_case_threshold_tamper | False | 1 | False | True |
| M14_duplicate_case_key | False | 1 | False | True |
| M15_nonfinite_candidate | False | 1 | False | True |
| M16_missing_solver_file | False | 2 | False | True |
| M17_coordinated_ct_rewrite | False | 0 | True | True |
| M18_unsafe_source_path | False | 1 | False | True |
| M19_diagnostic_scope_tamper | False | 1 | False | True |
| M20_payload_hash_omitted | False | 1 | False | True |

## 6. Error decision and limitations

The independent numeric reproduction gate is **PASS** at relative tolerance 1e-12. The physical M1 gate remains **FAIL** because no primary run is stationary; no claim of <3% physical error is made.

The audit does not run a solver, re-read the literature, or prove external validity. It proves scoped artifact reproducibility and detects the predeclared mutations. Independent review remains required.

## Reproduction

```bash
python tools/suboff_accuracy/x106_x49_numerical_provenance_audit.py --write
python tools/suboff_accuracy/x106_x49_numerical_provenance_audit.py --check
PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x106_test_x49_numerical_provenance_audit.py
```
