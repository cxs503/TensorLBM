# X135 — adversarial audit of the X134 strict confirmation-budget reference

**Disposition:** `REQUEST_CHANGES`. Target gate pass: **False**; X135 strict reference pass: **True**.

## 1. Case and contract

- Reviewed X134 commit: `a74e8e93c6a76ebb363e1abd534c5f89e997613c`.
- Contract: a strict confirmation-candidate reference must reject inconsistent cost accounting, semantically invalid REAL categories, and rows without a usable identity before selection.
- Frozen physical thresholds are unchanged; this audit does not alter the SUBOFF C_T acceptance standard.

## 2. Method and independence

- Rebuilt X134's committed audit and reproduced its five evidence rows, four budgets, 35 X125 counterexamples, and seven original controls.
- Applied 23 predeclared single-concept mutations to one valid row and compared X134.reference_selection_status with an independent Decimal/type-strict reference.
- Used eight positive controls, including cost-only and full budgets, to exclude a reject-all implementation.
- No solver steps, remote jobs, accelerator jobs, or physical C_T accuracy evaluation.
- Independence limitation: same executor and working-tree context; no second model or human reviewer repeated this audit.

## 3. Baseline reproduction

| metric | result |
|---|---:|
| X134 committed artifact reproduced | True |
| evidence source hashes | 5/5 |
| budget rows reproduced | 4/4 |
| X134 target defects reproduced | 35/35 |
| X134 original controls accepted | 7/7 |
| invalid numeric-coverage control present | True |

## 4. Counterexamples and controls

- X134 false accepts: **23/23**.
- X134 untyped exceptions: **0/23**.
- X135 strict reference rejections: **23/23**.
- Legal controls accepted by X134: **8/8**; by X135: **8/8**.

| case | family | mutation | X134 | X135 reference |
|---|---|---|---|---|
| B01 | budget_identity | wall_s differs from s_per_step times steps | ELIGIBLE | WITHHELD |
| B02 | budget_identity | wall_h differs from wall_s divided by 3600 | ELIGIBLE | WITHHELD |
| B03 | budget_identity | node_hours differs from wall_h times nodes | ELIGIBLE | WITHHELD |
| B04 | budget_identity | rank_hours differs from wall_h times procs | ELIGIBLE | WITHHELD |
| B05 | budget_identity | steps differs from the step-time identity | ELIGIBLE | WITHHELD |
| B06 | budget_identity | nodes differs from the node-hour identity | ELIGIBLE | WITHHELD |
| B07 | budget_identity | procs differs from the rank-hour identity | ELIGIBLE | WITHHELD |
| B08 | budget_pairing | nodes is positive but node_hours is null | ELIGIBLE | WITHHELD |
| B09 | budget_pairing | procs is positive but rank_hours is null | ELIGIBLE | WITHHELD |
| B10 | budget_pairing | node_hours is present but nodes is absent | ELIGIBLE | WITHHELD |
| B11 | budget_pairing | rank_hours is present but procs is absent | ELIGIBLE | WITHHELD |
| C01 | categorical_semantics | lattice REAL value is numeric | ELIGIBLE | WITHHELD |
| C02 | categorical_semantics | GEMM REAL value is numeric | ELIGIBLE | WITHHELD |
| C03 | categorical_semantics | checkpoint REAL value is numeric | ELIGIBLE | WITHHELD |
| C04 | categorical_semantics | collision REAL value is numeric | ELIGIBLE | WITHHELD |
| C05 | categorical_semantics | wall_treatment REAL value is numeric | ELIGIBLE | WITHHELD |
| C06 | categorical_semantics | lattice REAL value is negative numeric | ELIGIBLE | WITHHELD |
| C07 | categorical_semantics | GEMM REAL value is zero numeric | ELIGIBLE | WITHHELD |
| I01 | row_identity | row id is missing | ELIGIBLE | WITHHELD |
| I02 | row_identity | row id is null | ELIGIBLE | WITHHELD |
| I03 | row_identity | row id is empty | ELIGIBLE | WITHHELD |
| I04 | row_identity | row id is a list | ELIGIBLE | WITHHELD |
| I05 | row_identity | row id is boolean | ELIGIBLE | WITHHELD |

| control | description | X134 accepted | X135 accepted |
|---|---|---:|---:|
| L01 | full consistent budget and string categories | True | True |
| L02 | cost-only wall-hour budget | True | True |
| L03 | consistent two-node thirty-two-rank budget | True | True |
| L04 | zero Mach | True | True |
| L05 | L=120 with matching coverage | True | True |
| L06 | budget grade B | True | True |
| L07 | null node pair and consistent rank pair | True | True |
| L08 | empty withheld_reasons and two completed runs | True | True |

## 5. Severity-ranked findings

### F1 — HIGH — Strict reference never recomputes budget identities or count/cost pairing

- Blocking: True
- Evidence: 11/11 budget mutations were ELIGIBLE; X135 rejected 11/11.
- Remediation: When step-time fields are present, require all three and recompute wall_s, wall_h, node_hours, and rank_hours; require nodes/node_hours and procs/rank_hours to be paired.

### F2 — HIGH — REAL categorical dimensions accept numeric placeholders and nonpositive numbers

- Blocking: True
- Evidence: 7/7 categorical mutations were ELIGIBLE. X134's own C04 legal control is a numeric-coverage row, which is not semantically categorical.
- Remediation: Require non-empty strings for lattice, GEMM, checkpoint, collision, and wall_treatment; replace the numeric-coverage legal control with a string-category control.

### F3 — HIGH — Row identity is not validated before candidate selection

- Blocking: True
- Evidence: 5/5 missing, null, empty, container, or boolean ids were ELIGIBLE.
- Remediation: Require a non-empty string id before a row can be eligible; catalog-level validation should also reject duplicate ids.

### F4 — MEDIUM — Existing X134 tests encode the invalid numeric-category control

- Blocking: False
- Evidence: X134 test_legal_controls_are_accepted requires C04 to pass, so the current green suite protects the categorical false-accept behavior.
- Remediation: Add invariant tests for budget identities, count/cost pairing, categorical string semantics, and row identity rather than only replaying X125 probes.

## 6. Checks not run and overstated claims avoided

- Remote solver execution
- Independent run-length wall-clock validation
- Main-anchor C_T accuracy or stationarity
- Full repository test suite
- Independent second-model review
- Catalog-level duplicate-id selection test
- Concurrency, permissions, rollback, and large-allocation exhaustion

- No archived or new C_T is claimed accurate or stationary
- No engineering acceptance or independent verification is claimed
- The X134 baseline and current zero-eligible X119 snapshot are preserved

## 7. Error judgment and disposition

The X134 baseline is reproduced, but its strict reference is insufficient: **23/23** predeclared malformed cases were accepted, while X135 rejected **23/23** and accepted **8/8** legal controls.

Physical C_T error against the experimental anchor is **not evaluated** because no solver run was performed; the answer to “within 3%?” is therefore **not evaluated**, not passed.

**REQUEST_CHANGES** — X134's strict reference still accepts inconsistent budgets, numeric categorical placeholders, and missing or malformed row ids; do not use it to promote future confirmation candidates until repaired.

Status: **待独立复核**.
