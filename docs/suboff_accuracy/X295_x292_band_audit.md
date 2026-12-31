# X295 — independent adversarial audit of the X292 SP1 RANS reference band

**Scope** — solver steps 0, remote jobs 0, GPU jobs 0, node hours 0.0. Independent recomputation and adversarial audit of a checked-in reference-qualification artifact. No flow solver was run and no acceptance verdict is inferred for any solver.

**Disposition** — the numeric content of the audited entry is reproducible and its conservative classification survives every predeclared variant; the SP1-facing documentation is incomplete and one provenance claim is stronger than the mechanism behind it. This is a reference-qualification audit, not an acceptance verdict.

## 1 Headline numbers (recomputed independently)

| quantity | value |
|---|---:|
| `transfer_factor_model_B` | 1.021808 |
| `transfer_pct_model_B` | 2.180780 |
| `transfer_pct_model_A_max` | 1.984244 |
| `spread_all_over_min_pct` | 2.848791 |
| `spread_finest_per_solver_pct` | 0.769433 |
| `n_raw_inside_strict_3pct` | 8 |
| `n_model_A_inside_strict_3pct` | 8 |
| `n_model_B_inside_strict_3pct` | 7 |

## 2 Input binding and reproducibility

Inputs bound by hash: 6 of 6.

| input | recorded sha256 (first 12) | match | bytes |
|---|---|---|---:|
| `benchmarks/LBM-SUBOFF-BENCH/case.json` | `2ce4473a47e6` | true | 17702 |
| `benchmarks/LBM-SUBOFF-BENCH/results.json` | `6bcd7fd92acb` | true | 43801 |
| `docs/suboff_accuracy/SP0_analysis.json` | `b6fdaa167fe9` | true | 12112 |
| `docs/suboff_accuracy/X181_of12_band.json` | `16120d40c2d2` | true | 50801 |
| `docs/suboff_accuracy/X181_of12_band_source.json` | `3af0be88475b` | true | 26476 |
| `docs/suboff_accuracy/X258_sp1_budget.md` | `99ed0bfa396f` | true | 7203 |

- audited tool in check mode: rc = 0
- isolated regeneration: rc = 0, JSON byte identical = true (31870 bytes)
- renderer: rc = 0, Markdown byte identical = true (13318 bytes)

## 3 Independent recomputation

Fields compared: 432 (numeric 354); over tolerance: 0; largest material relative difference 2.109141e-13 at `re_transfer.records[5].model_spread_pct`; 14 fields differ only at machine-epsilon level (ratios of nearly equal quantities or quantities below the audit tolerance).

Transcription faithfulness: 8 of 8 source records have a quoted table row that contains every transcribed cell.

## 4 Definition and provenance audit

- spread metric documented in JSON: false; in Markdown: false; published value matches the convention `over_min`

| candidate convention | spread (%) |
|---|---:|
| `over_min` | 2.848791 |
| `over_mean` | 2.822191 |
| `over_anchor_analytic` | 2.794359 |
| `over_anchor_case` | 2.797365 |

- decision threshold of the third reason: 1.500000 %, documented in the artifact: false; the artifact publishes the ratio to the full strict gate (0.726927) instead
- alternative outcome class documented: false
- SP1 proposal components with a basis field: 0 of 4
- threshold 1.000000 % is defined for: spread of four recomputation paths of C_T_ref_S0; applied to: spread of eight RANS solver records (two solvers, eight meshes); source cited in the artifact: false
- upstream disclaimer about the experimental table recorded: false
- records whose Reynolds number cannot be recomputed from their own conditions: 4 of 8 (standalone:64512, standalone:94208, standalone:153600, standalone:192000); flagged in the artifact: false

## 5 Sensitivity of the classification

| variant | records | spread (%) | transfer (%) | class | reasons |
|---|---:|---:|---:|---|---|
| `V0_as_published` | 8 | 2.8488 | 2.1808 | diagnostic_only | re_mismatch_with_main_anchor, spread_above_transcription_level_threshold, re_transfer_comparable_to_strict_gate |
| `V1_model_A_transfer` | 8 | 2.8488 | 1.9842 | diagnostic_only | re_mismatch_with_main_anchor, spread_above_transcription_level_threshold, re_transfer_comparable_to_strict_gate |
| `V2_openfoam12_only` | 4 | 0.6633 | 2.1808 | diagnostic_only | re_mismatch_with_main_anchor, re_transfer_comparable_to_strict_gate |
| `V3_drop_coarsest_standalone` | 7 | 1.4154 | 2.1808 | diagnostic_only | re_mismatch_with_main_anchor, spread_above_transcription_level_threshold, re_transfer_comparable_to_strict_gate |
| `V4_finest_mesh_per_solver` | 2 | 0.7694 | 2.1808 | diagnostic_only | re_mismatch_with_main_anchor, re_transfer_comparable_to_strict_gate |
| `V5_anchor_Re_1p2e7` | 8 | 2.8488 | 1.6601 | diagnostic_only | re_mismatch_with_main_anchor, spread_above_transcription_level_threshold, re_transfer_comparable_to_strict_gate |

Class flips: none
Strict-window counts on the case wet-area basis: model A 8 of 8, model B 7 of 8.
Transfer sensitivity: dlnC_F/dlnRe = -0.171447; a Reynolds error of 5.833 % moves the transferred C_T by 1 %.

## 6 Mutation tests against the audited tool

Predeclared mutations caught: 6 of 6; mutations that passed silently: 1.

| mutation | predeclared | rc | caught | output changed | note |
|---|---|---:|---|---|---|
| `M1_cd_last_digit` | true | 1 | true | false | ContractError: independent recomputation disagrees with the audited band |
| `M2_rho_998_to_1000` | true | 1 | true | false | ContractError: of12:382279: stated Re_L is inconsistent with its own U/L/mu/rho |
| `M3_re_to_anchor` | true | 1 | true | false | ContractError: of12:382279: stated Re_L is inconsistent with its own U/L/mu/rho |
| `M4_closure_break` | true | 1 | true | false | ContractError: of12:382279: pressure+viscous does not close on the total Cd |
| `M5_drop_record` | true | 1 | true | false | ContractError: expected 4 OpenFOAM-12 and 4 standalone records |
| `M6_case_wsa` | true | 1 | true | false | ContractError: anchor cross-check ct_case_vs_sp0 failed (1.334e-03) |
| `M7_consistent_retranscription` | false | 0 | false | true | exploratory: source (raw+typed+excerpt+excerpt hash) and audited band edited consistently, simulating a re-transcription |

## 7 Findings

### F7 (high) — provenance chain has no external anchor inside the repository

A consistent edit of the source cells, the quoted excerpt, its hash and the audited band passes every contract check and rewrites the artifact silently; the recorded hash of the upstream file cannot be verified here.

- impact: the source-binding claim overstates the guarantee; no actual transcription error was found, and the injected one-digit error does not change the classification or the transfer
- evidence:
  - `mutation`: M7_consistent_retranscription
  - `rc`: 0
  - `record0_C_T_rel_drift`: 1.089188e-08
  - `output_probe`: `{"rans_records[0].C_T_wetted_SP0": {"mutated": 0.0031058097374435283, "committed": 0.003105809703615415}, "rans_records[0].decomposition_residual_abs": {"mutated": 1.000000013351432e-09, "committed": 1.3877787807814457e-17}, "rans_band.all.spread_pct": {"mutated": 2.8487914407901993, "committed": 2.8487914407901993}, "re_transfer.transfer_pct": {"mutated": 2.180779564595814, "committed": 2.1807795`
  - `excerpt_faithfulness`: `{"n_records": 8, "n_rows_found": 8, "rows": [{"record_id": "of12:382279", "n_cells_checked": 5, "n_table_rows": 6, "row_found": true}, {"record_id": "of12:404467", "n_cells_checked": 5, "n_table_rows": 6, "row_found": true}, {"record_id": "of12:835814", "n_cells_checked": 5, "n_table_rows": 6, "row_found": true}, {"record_id": "of12:1379617", "n_cells_checked": 5, "n_table_rows": 6, "row_found": t`
  - `committed_closure_residuals_abs`: `[{"record_id": "of12:382279", "residual_abs": 1.3877787807814457e-17}, {"record_id": "of12:835814", "residual_abs": 9.999999994736442e-10}]`

### F1 (medium) — spread metric is not defined in the artifact

The published spread is (max-min)/min of the raw C_T values; the artifact neither states this nor offers the alternative conventions.

- impact: the SP1-facing figure is only reproducible under an undocumented convention; the candidate conventions differ by up to 0.0544 percentage points
- evidence:
  - `documented_in_json`: false
  - `documented_in_md`: false
  - `matching_definition`: over_min
  - `candidate_values_pct`: `{"over_min": 2.8487914407902215, "over_mean": 2.822191046556857, "over_anchor_analytic": 2.7943589499080024, "over_anchor_case": 2.7973649355761827}`
  - `spread_between_conventions_pp`: 0.054432

### F2 (medium) — the classification rule is not documented in the artifact

The decision threshold of the third reason (1.5 percent, half of the strict gate) and the alternative outcome class exist only in the tool source.

- impact: an SP1 reader cannot reproduce or contest the classification from the artifact alone
- evidence:
  - `decision_threshold_pct`: 1.500000
  - `threshold_documented`: false
  - `alternative_class_documented`: false
  - `published_ratio_to_full_gate`: 0.726927

### F3 (medium) — SP1 proposal components carry no basis annotation

The proposal row mixes raw-band spreads with transfer-model quantities; none of the components declares its basis.

- impact: a budget owner can quote a raw-basis spread next to a transferred quantity
- evidence:
  - `n_components`: 4
  - `n_with_basis_field`: 0
  - `names`: `["rans_band_spread_all_records", "rans_band_spread_openfoam12", "re_transfer_total_scaling", "re_transfer_model_spread"]`

### F4 (medium) — transcription threshold applied across semantics without citation

The 1 percent threshold comes from the reference gate of the benchmark case, whose definition concerns the spread of four recomputation paths of the experimental reference, not the spread of solver records; the artifact does not cite the source.

- impact: the reason reads as a quality statement about the band although the gate was designed for transcription consistency
- evidence:
  - `value_pct`: 1.000000
  - `case_definition`: the four independent recomputation paths for C_T_ref_S0 must agree pairwise within 1% (they are transcriptions of the same primary table, so the spread must be at the transcription level, not at the physics level).
  - `definition_subject`: spread of four recomputation paths of C_T_ref_S0
  - `applied_to`: spread of eight RANS solver records (two solvers, eight meshes)
  - `source_cited_in_artifact`: false

### F5 (medium) — upstream disclaimer about the experimental table is not recorded

The quoted upstream source states that its 19-point experimental table belongs to Re_L = 12e6, is pending audit, and is not mixed with its Re_L = 13.218e6 results; the artifact performs that mixed comparison without recording the disclaimer.

- impact: the qualification of the second reference is incomplete
- evidence:
  - `upstream_statement_recorded`: false

### F6 (medium) — Reynolds number of half of the band is not self-verifiable

Four of the eight records carry no viscosity in their operating conditions, so the Reynolds number that drives the whole Re transfer cannot be recomputed from the record itself.

- impact: a Reynolds error of 5.83 percent would move the transferred C_T by one percent
- evidence:
  - `n_unverified`: 4
  - `unverified_record_ids`: `["standalone:64512", "standalone:94208", "standalone:153600", "standalone:192000"]`
  - `flagged_in_artifact`: false
  - `transfer_factor_sensitivity`: `{"dlnCF_dlnRe": -0.17144701273498333, "re_error_pct_for_1pct_ct_error": 5.832705884154215}`

### F9 (medium) — the headline spread is dominated by unconverged meshes

The all-record spread is 3.70 times the spread of the finest mesh of each solver; the artifact states the limitation but the proposal row still lists the all-record value first and offers no converged subset.

- impact: quoting the all-record spread as reference disagreement overstates it
- evidence:
  - `spread_all_records_pct`: 2.848791
  - `spread_finest_per_solver_pct`: 0.769433
  - `ratio`: 3.702454
  - `variant`: `{"variant": "V4_finest_mesh_per_solver", "n_records": 2, "spread_pct_over_min": 0.7694333075741744, "transfer_pct": 2.180779564595814, "transfer_pct_min": null, "class": "diagnostic_only", "acceptance_use": "prohibited", "reasons": ["re_mismatch_with_main_anchor", "re_transfer_comparable_to_strict_gate"], "class_at_transfer_pct_min": null, "reasons_at_transfer_pct_min": null, "note": "finest mesh `

### F10 (low) — margin of the third reason depends on the anchor Reynolds number

With the anchor Reynolds number taken from the rounded value quoted upstream, the transfer falls to 1.6601 percent, leaving 0.1601 percentage points of margin above the decision threshold.

- impact: the reason is robust but its margin is not reported
- evidence:
  - `as_published_transfer_pct`: 2.180780
  - `variant_transfer_pct`: 1.660106
  - `decision_threshold_pct`: 1.500000

### F11 (info) — classification is robust to the predeclared variants

No variant flips the diagnostic-only classification.

- impact: the conservative conclusion does not depend on the audited choices
- evidence:
  - `class_flips`: `[]`
  - `variants`: `["V0_as_published", "V1_model_A_transfer", "V2_openfoam12_only", "V3_drop_coarsest_standalone", "V4_finest_mesh_per_solver", "V5_anchor_Re_1p2e7"]`

### F8 (info) — independent recomputation confirms the published numbers

Every recomputed field agrees with the committed artifact within the declared tolerance and the artifact regenerates byte-identically.

- impact: the numeric content of the entry is reproducible
- evidence:
  - `n_compared`: 432
  - `n_over_tolerance`: 0
  - `max_rel_diff`: 2.109141e-13
  - `max_rel_diff_path`: re_transfer.records[5].model_spread_pct
  - `n_epsilon_level_differences`: 14
  - `json_byte_identical`: true
  - `md_byte_identical`: true
  - `n_inputs_bound`: 6
  - `n_predeclared_mutations_caught`: 6

## 8 Checks not run and limits

- No flow solver was executed; no remote job was submitted.
- The upstream documents of the sister repository are not present here, so the recorded upstream file hashes could not be verified.
- The audit re-implements the published definitions; it does not re-derive the physical validity of the ITTC-1957 transfer model, which the audited entry already labels as a model-based estimate.
- This audit was produced by the same model family as the audited entry; independent review by a different model family is pending.

