# X195 — adversarial audit of the X189 strict confirmation-budget gate

## 1. Case and contract

X189 is a strict repair gate for confirmation-budget evidence. Its public contract is to reject unregistered identities, inconsistent semantics, unbound metadata, and incomplete costs. This audit asks a narrower question: can a payload add top-level engineering claims, row-level stationarity/C_T claims, or extra coverage physical dimensions and still remain eligible? The predeclared contract is 10/10 X189 false accepts, 10/10 X195 rejections, canonical acceptance with zero eligible rows, and 8/8 legal controls accepted.

## 2. Method

Each mutation starts from the same fully bound X143 control row and changes one concept. X189 and X195 are called on deep-copied payloads. X195 first rejects unbound claim fields, then delegates the remaining row/plan/source/cost checks to the target baseline. The frozen anchor is recomputed directly from the checked-in case and reference table; budget identities are recomputed with decimal arithmetic. No solver is run.

## 3. Results

| metric | result |
|---|---:|
| X189 false accepts | 10/10 |
| X195 strict rejections | 10/10 |
| X195 legal controls accepted | 8/8 |
| canonical archive accepted | True |
| independent anchor max relative difference | 0.000e+00 |
| independent budget identity max relative difference | 0.000e+00 |

### Mutation replay

| id | family | mutated claim | X189 selected | X195 rejected |
|---|---|---|---|---|
| M01 | top_level_cfd_claim | set top-level cfd_validation=true | x143_valid_control | True |
| M02 | top_level_physical_claim | set top-level physical_C_T_accuracy_evaluated=true | x143_valid_control | True |
| M03 | top_level_acceptance_claim | set top-level engineering_acceptance=PASS | x143_valid_control | True |
| M04 | row_stationarity_claim | add row stationary=true | x143_valid_control | True |
| M05 | row_C_T_claim | add row C_T=0.003142 | x143_valid_control | True |
| M06 | row_physical_claim | add row physical_C_T_accuracy_evaluated=true | x143_valid_control | True |
| M07 | row_acceptance_claim | add row engineering_acceptance=PASS | x143_valid_control | True |
| M08 | coverage_C_T_dimension | add extra coverage C_T dimension | x143_valid_control | True |
| M09 | coverage_error_dimension | add extra coverage physical_error_pct=-100 | x143_valid_control | True |
| M10 | top_level_disposition_claim | set top-level disposition=APPROVED | x143_valid_control | True |

### Legal controls

| control | description | X195 accepted |
|---|---|---|
| L01 | L=240 exact ten-flow-through minimum with bound run metadata | True |
| L02 | L=120 exact ten-flow-through minimum | True |
| L03 | zero Mach | True |
| L04 | Mach 0.249 below the exclusive limit | True |
| L05 | smallk GEMM backend | True |
| L06 | BGK collision | True |
| L07 | bounce-back wall treatment | True |
| L08 | 20 total flow-throughs with two warm-up and 18 sampled | True |

## 4. Figure

No field plot is included because this is a static evidence-integrity audit with zero solver steps. The mutation and legal-control tables are the complete result figures; the progress report also includes a mutation-disposition plot.

## 5. Findings and limitations

- **X195-F1 (HIGH) — Top-level engineering and disposition claims are not bound.** M01-M03 and M10 set cfd_validation, physical_C_T_accuracy_evaluated, engineering_acceptance, or disposition while X189 still selected the control row. Impact: A payload can assert CFD validation, physical accuracy, engineering acceptance, or approval without any supporting run. Remediation: Require validation flags to be false, acceptance to remain pending, and disposition to remain REQUEST_CHANGES.
- **X195-F2 (HIGH) — Row-level stationarity and C_T claims are not bound.** M04-M07 added stationary, C_T, physical_C_T_accuracy_evaluated, or engineering_acceptance fields; X189 eligible_count remained 1 and selected_id remained x143_valid_control. Impact: An unsteady or unvalidated candidate can carry fabricated physical claims into downstream budget consumers. Remediation: Reject unregistered row-level physical, stationarity, verdict, and acceptance claim fields.
- **X195-F3 (HIGH) — Extra coverage dimensions can smuggle physical result claims.** M08 added C_T=0.003142 and M09 added physical_error_pct=-100 as extra REAL coverage dimensions; both remained eligible. Impact: Coverage semantics can be confused with result or error claims, including impossible negative error values. Remediation: Reject unregistered physical-result and error dimensions in coverage while retaining safe extra configuration dimensions.
- **X195-F4 (MEDIUM) — The X189 mutation campaign omits claim-binding families.** X189 reports 36 passing tests and 10/10 rejections, but none of its ten mutations adds top-level, row-level, or extra-coverage physical claims. Impact: A green self-test does not establish semantic completeness of the strict gate. Remediation: Add predeclared claim-binding mutations and legal controls to the regression suite.

Checks not run:
- Flow-solver execution, stationarity, grid convergence, and experimental C_T accuracy.
- Remote or accelerator jobs.
- Independent reproduction of the underlying confirmation-budget runs.
- Concurrency, permissions, rollback, and resource-exhaustion testing.
- Different-model independent review.

Independence limitations:
- Same repository and executor; no different-model review.
- X195 independently implements the missing claim-binding layer but delegates baseline row, plan, source, and cost checks to X189/X180.
- Anchor and budget identities are recomputed by separately coded arithmetic in this tool.

## 6. Error judgment and disposition

The independent anchor maximum relative difference is **0.000e+00** and the budget-identity maximum relative difference is **0.000e+00**, both below the predeclared `1e-12` threshold. These are evidence-consistency errors, not errors against the SUBOFF experimental anchor. The question “physical C_T error <3%?” is **not evaluated** because no solver result or qualified steady C_T is produced.

**Disposition: REQUEST_CHANGES_TO_X189_STRICT_GATE.** The X195 layer passes its canonical/mutation/control contract, but engineering acceptance remains pending independent review by a different model family.
