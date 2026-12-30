# X197 — adversarial audit of the X195 claim-binding gate

## 1. Case and contract

X195 adds a claim blacklist before the X189 confirmation-budget gate. This audit asks whether aliases, nested objects, and canonical metadata values can still carry unsupported engineering-pass claims. The predeclared contract is 12/12 X195 false accepts, 12/12 X197 rejections, canonical acceptance with zero eligible rows, and 10/10 legal controls accepted.

## 2. Method

Each mutation starts from the same fully bound X143 control row and changes one concept. X197 rejects exact approval tokens, freezes top-level and per-row schemas, authenticates canonical metadata, normalizes coverage dimension names, and then delegates remaining checks to X195/X189. The X195 archived summary and stable hash are independently recomputed. No solver is run.

## 3. Results

| metric | result |
|---|---:|
| X195 false accepts | 12/12 |
| X197 strict rejections | 12/12 |
| X197 legal controls accepted | 10/10 |
| canonical archive accepted | True |
| independent X195 summary max relative difference | 0.000e+00 |

### Mutation replay

| id | family | mutated claim | X195 selected | X197 rejected |
|---|---|---|---|---|
| M01 | top_level_alias | add top-level C_T result alias | x143_valid_control | True |
| M02 | top_level_alias | add top-level validated alias | x143_valid_control | True |
| M03 | canonical_metadata_value | set canonical status to PASS | x143_valid_control | True |
| M04 | nested_top_level_claim | replace summary with nested acceptance claim | x143_valid_control | True |
| M05 | nested_top_level_claim | add nested claims object | x143_valid_control | True |
| M06 | nested_row_claim | add row result object with C_T | x143_valid_control | True |
| M07 | row_alias | add row accuracy=PASS | x143_valid_control | True |
| M08 | row_alias | add row note carrying acceptance claim | x143_valid_control | True |
| M09 | coverage_case_alias | add lowercase ct coverage dimension | x143_valid_control | True |
| M10 | coverage_whitespace_alias | add trailing-space C_T coverage dimension | x143_valid_control | True |
| M11 | coverage_punctuation_alias | add hyphenated engineering-acceptance dimension | x143_valid_control | True |
| M12 | row_alias | add stationary_status claim | x143_valid_control | True |

### Legal controls

| control | description | X197 accepted |
|---|---|---|
| L01 | L=240 exact ten-flow-through minimum with bound run metadata | True |
| L02 | L=120 exact ten-flow-through minimum | True |
| L03 | zero Mach | True |
| L04 | Mach 0.249 below the exclusive limit | True |
| L05 | smallk GEMM backend | True |
| L06 | BGK collision | True |
| L07 | bounce-back wall treatment | True |
| L08 | 20 total flow-throughs with two warm-up and 18 sampled | True |
| L09 | explicit false validation flags and pending acceptance remain legal | True |
| L10 | safe extra turbulence coverage dimension remains legal | True |

## 4. Figure

No field plot is included because this is a static evidence-integrity audit with zero solver steps. The mutation and legal-control tables are the complete result figures; the progress report also includes a mutation-disposition plot.

## 5. Findings and limitations

- **X197-F1 (HIGH) — Top-level claim aliases and nested claims are not schema-bound.** M01-M05 added C_T, validated, status=PASS, a summary acceptance claim, or a claims object; X195 still selected x143_valid_control. Impact: A budget payload can carry an unsupported engineering-pass claim outside the small X195 blacklist. Remediation: Freeze the top-level key set and canonical metadata values; reject unknown and nested claim objects.
- **X197-F2 (HIGH) — Row-level aliases bypass the exact claim blacklist.** M06-M08 and M12 added result, accuracy, note, or stationary_status fields; X195 still selected the control row. Impact: A candidate can assert physical accuracy or stationarity through unregistered row fields. Remediation: Bind each registered row id to its exact archived or synthetic-control schema.
- **X197-F3 (HIGH) — Coverage dimension names are not normalized before claim checks.** M09-M11 used ct, C_T with trailing whitespace, and engineering-acceptance; all remained eligible under X195. Impact: Case, whitespace, and punctuation aliases can smuggle physical-result or acceptance dimensions into coverage. Remediation: Normalize coverage dimension names and reject normalized claim aliases while preserving safe extras.
- **X197-F4 (MEDIUM) — Canonical metadata values are present but not authenticated.** M03 changed status to PASS and M04 replaced summary with an acceptance claim; X195 did not bind either canonical field. Impact: A payload can borrow canonical metadata keys while changing their engineering meaning. Remediation: Require canonical metadata to match the frozen archive exactly and require the exact frozen rows when metadata is present.

Checks not run:
- Flow-solver execution, stationarity, grid convergence, and experimental C_T accuracy.
- Remote or accelerator jobs.
- Independent reproduction of the underlying confirmation-budget runs.
- Concurrency, permissions, rollback, and resource-exhaustion testing.
- Different-model independent review.

Independence limitations:
- Same repository and executor; no different-model review.
- X197 independently implements schema and normalization checks but delegates baseline row, plan, source, and cost checks to X195/X189/X180.
- The X195 summary and stable hash are recomputed from its archived JSON without calling its report builder.

## 6. Error judgment and disposition

The independently recomputed X195 summary maximum relative difference is **0.000e+00**, below the predeclared `1e-12` threshold. This is an evidence-consistency result, not an error against the SUBOFF experimental anchor. The question “physical C_T error <3%?” is **not evaluated** because no solver result or qualified steady C_T is produced.

**Disposition: REQUEST_CHANGES_TO_X195_STRICT_GATE.** The X197 layer passes its canonical/mutation/control contract, but engineering acceptance remains pending independent review by a different model family.
