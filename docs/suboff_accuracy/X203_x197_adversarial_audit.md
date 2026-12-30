# X203 — adversarial audit of the X197 confirmation-budget claim gate

## 1. Scope and preregistration

Target commit: `bd92993b24847ab5608444ceb25aa9c33a99f0e6`. The predeclared contract is 12/12 X197 false accepts, 12/12 X203 rejections, 4/4 canonical type-alias reproductions and rejections, canonical acceptance, and 10/10 legal controls accepted.

## 2. Method

Each primary mutation starts from the same fully bound X143 control row and changes one claim concept. X203 adds recursive key/value claim inspection, NFKC normalization, canonical ASCII coverage names, and type-sensitive canonical equality before delegating to X197. Four supplemental mutations test Python bool/int aliasing in canonical metadata and rows. No solver is run.

## 3. Results

| metric | result |
|---|---:|
| X197 primary false accepts | 12/12 |
| X203 primary strict rejections | 12/12 |
| X197 type-alias false accepts | 4/4 |
| X203 type-alias strict rejections | 4/4 |
| X203 legal controls accepted | 10/10 |
| canonical archive accepted | True |
| independent anchor max relative difference | 0.000e+00 |

### Primary mutation replay

| id | family | mutated claim | X197 selected | X203 rejected |
|---|---|---|---|---|
| M01 | claim_key | add coverage key PASS=1 | x143_valid_control | True |
| M02 | claim_alias_key | add coverage key engineering_accepted=1 | x143_valid_control | True |
| M03 | claim_alias_key | add coverage key independent_pass=1 | x143_valid_control | True |
| M04 | physical_result_alias | add coverage key physical_accuracy_pct=0 | x143_valid_control | True |
| M05 | unicode_dimension | add fullwidth C_T coverage dimension | x143_valid_control | True |
| M06 | unicode_dimension | add Greek-Tau C_T coverage dimension | x143_valid_control | True |
| M07 | unicode_claim | add Chinese acceptance-claim coverage key | x143_valid_control | True |
| M08 | compound_claim_value | set safe coverage value to PASS_engineering_accepted | x143_valid_control | True |
| M09 | unicode_claim_value | set safe coverage value to Chinese acceptance claim | x143_valid_control | True |
| M10 | claim_alias_value | set safe coverage value to engineering_accepted | x143_valid_control | True |
| M11 | compound_claim_value | set safe coverage value to validated_engineering | x143_valid_control | True |
| M12 | claim_alias_key | add coverage key validation_passed=1 | x143_valid_control | True |

### Canonical type-alias replay

| id | family | mutation | X197 accepted | X203 rejected |
|---|---|---|---|---|
| T01 | canonical_numeric_bool_alias | summary zero becomes false | True | True |
| T02 | canonical_numeric_bool_alias | coverage count one becomes true | True | True |
| T03 | row_numeric_bool_alias | archive row nodes one becomes true | True | True |
| T04 | budget_numeric_bool_alias | archive budget nodes one becomes true | True | True |

### Legal controls

| control | description | X203 accepted |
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

No field plot is included because this is a static evidence-integrity audit with zero solver steps. The mutation, type-alias, and legal-control tables are the complete result figures; the progress report also includes a mutation-disposition plot.

## 5. Findings and limitations

- **X203-F1 (HIGH) — Claim scanning checks exact value tokens but not keys or compounds.** M01-M04 and M08-M12 add claim-bearing coverage keys or compound/alias values; X197 still selects x143_valid_control. Impact: A candidate can assert approval, validation, or physical accuracy outside the small exact-token blacklist. Remediation: Recursively inspect keys and values using Unicode-normalized claim components; reject compound and alias tokens.
- **X203-F2 (HIGH) — Coverage dimension normalization is incomplete and ASCII-biased.** M05-M07 use fullwidth Latin, Greek-Tau, or Chinese claim dimensions; all remain eligible under X197. Impact: Unicode aliases can smuggle C_T or acceptance dimensions into coverage and downstream budget consumers. Remediation: Require canonical ASCII dimension names after NFKC normalization and reject normalized claim components.
- **X203-F3 (HIGH) — Canonical and row equality aliases booleans with integers.** T01-T04 change 0/1 counts or node counts to false/true; X197 accepts all four canonical payloads. Impact: Evidence counts and resource metadata can change JSON type without detection, weakening machine-readable provenance. Remediation: Use recursive type-sensitive equality for canonical metadata and archived rows.
- **X203-F4 (MEDIUM) — The X197 mutation campaign does not cover semantic or type aliases.** X197 reports 12/12 rejections, but all twelve predeclared cases are rejected by its new schema/token checks; none exercises compound tokens, Unicode aliases, or bool/int equality. Impact: A green self-test does not establish completeness of the strict claim gate. Remediation: Add the X203 primary and type-alias campaigns plus legal controls to regression coverage.

Checks not run:
- Flow-solver execution, stationarity, grid convergence, and experimental C_T accuracy.
- Remote or accelerator jobs.
- Independent reproduction of the underlying confirmation-budget runs.
- Concurrency, permissions, rollback, and resource-exhaustion testing.
- Different-model independent review.

Independence limitations:
- Same repository and executor; no different-model review.
- X203 independently implements typed equality and recursive semantic checks but delegates baseline row, plan, source, and cost checks to X197/X195/X189.
- The anchor and control identity are recomputed from checked-in sources without calling the report builder.

## 6. Error judgment and disposition

The independently recomputed anchor maximum relative difference is **0.000e+00**, below the predeclared `1e-12` threshold. This is an evidence-consistency result, not an error against the SUBOFF experimental anchor. The question “physical C_T error <3%?” is **not evaluated** because no solver result or qualified steady C_T is produced.

**Disposition: REQUEST_CHANGES_TO_X197_STRICT_GATE.** The X203 layer passes its canonical/mutation/control contract, but engineering acceptance remains pending independent review by a different model family.
