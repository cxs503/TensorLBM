# X141 — adversarial audit of the X135 strict confirmation-candidate reference

**Disposition:** `REQUEST_CHANGES`. Target gate pass: **False**; X141 strict reference pass: **True**.

## 1. Case and contract

- Reviewed X135 commit: `5c689aab6b1133333dd604178dae7ead347a2eb7`.
- Contract: a strict confirmation-candidate reference must reject rows that cannot meet the frozen ten-flow-through minimum, carry an invalid explicit plan, exceed the production Mach preflight range, or lack verified source provenance before selection.
- Frozen physical thresholds are unchanged; this audit does not alter the SUBOFF C_T acceptance standard.

## 2. Method and independence

- Rebuilt X135's committed audit and reproduced its four source hashes, 23 X134 counterexamples, and eight legal controls.
- Applied 18 predeclared single-concept mutations to one valid row and compared X135.strict_selection_status with an independent Decimal/plan/Mach/SHA-256 reference.
- Used eight positive controls to exclude a reject-all implementation.
- No solver steps, remote jobs, accelerator jobs, or physical C_T accuracy evaluation.
- Independence limitation: same executor and working-tree context; no second model or human reviewer repeated this audit.

## 3. Baseline reproduction

| metric | result |
|---|---:|
| X135 committed artifact reproduced | True |
| source hashes | 4/4 |
| X135 probes reproduced | 23 |
| X135 false accepts reproduced | 23 |
| X135 legal controls reproduced | 8/8 |

## 4. Counterexamples and controls

- X135 false accepts: **18/18**.
- X135 untyped exceptions: **0/18**.
- X141 strict reference rejections: **18/18**.
- Legal controls accepted by X135: **8/8**; by X141: **8/8**.

| case | family | mutation | X135 | X141 reference |
|---|---|---|---|---|
| P01 | protocol_length | cost-only budget has no step-time evidence | ELIGIBLE | WITHHELD |
| P02 | protocol_length | one-step budget is internally consistent | ELIGIBLE | WITHHELD |
| P03 | protocol_length | L=240 budget is one step below ten flow-throughs | ELIGIBLE | WITHHELD |
| P04 | protocol_length | L=120 budget is one step below ten flow-throughs | ELIGIBLE | WITHHELD |
| P05 | protocol_length | huge L keeps the L=240 step count | ELIGIBLE | WITHHELD |
| P06 | protocol_plan | protocol_plan total_steps differs from budget steps | ELIGIBLE | WITHHELD |
| P07 | protocol_plan | protocol_plan has zero warm-up steps | ELIGIBLE | WITHHELD |
| P08 | protocol_plan | protocol_plan sample fraction is 0.1 | ELIGIBLE | WITHHELD |
| P09 | protocol_plan | protocol_plan has only seven sample blocks | ELIGIBLE | WITHHELD |
| P10 | protocol_plan | protocol_plan has only nine total flow-throughs | ELIGIBLE | WITHHELD |
| P11 | protocol_plan | protocol_plan physical FTT is off by one | ELIGIBLE | WITHHELD |
| P12 | protocol_plan | protocol_plan L differs from row L | ELIGIBLE | WITHHELD |
| M01 | mach_range | Mach equals the excluded 0.25 limit | ELIGIBLE | WITHHELD |
| M02 | mach_range | Mach is 1.0 | ELIGIBLE | WITHHELD |
| M03 | mach_range | Mach is 1e308 | ELIGIBLE | WITHHELD |
| V01 | source_provenance | source_hash_match is true but source_files is empty | ELIGIBLE | WITHHELD |
| V02 | source_provenance | source file hash is wrong | ELIGIBLE | WITHHELD |
| V03 | source_provenance | source file path escapes the repository | ELIGIBLE | WITHHELD |

| control | description | X135 accepted | X141 accepted |
|---|---|---:|---:|
| L01 | full consistent L=240 budget and verified source | True | True |
| L02 | L=120 with exactly ten flow-throughs | True | True |
| L03 | valid explicit protocol_plan | True | True |
| L04 | zero Mach | True | True |
| L05 | Mach 0.249 below the frozen limit | True | True |
| L06 | budget grade B | True | True |
| L07 | null node pair with consistent rank pair | True | True |
| L08 | two completed runs and empty withheld_reasons | True | True |

## 5. Severity-ranked findings

### F1 — HIGH — Confirmation candidates need not meet the ten-flow-through step minimum

- Blocking: True
- Evidence: 5/5 under-length or cost-only rows were ELIGIBLE; X141 rejected 5/5.
- Remediation: Require s_per_step, steps, and wall_s for confirmation candidates and reject steps below ten physical flow-throughs computed from L and the frozen confirmation defaults.

### F2 — HIGH — An explicit protocol_plan is ignored rather than validated

- Blocking: True
- Evidence: 7/7 malformed plans were ELIGIBLE; X141 rejected 7/7.
- Remediation: When protocol_plan is present, recompute physical FTT and validate warm-up, sample blocks, sample fraction, total steps, and row/budget binding before selection.

### F3 — HIGH — Mach values at or above the production preflight limit are accepted

- Blocking: True
- Evidence: 3/3 Mach mutations were ELIGIBLE; X141 rejected 3/3.
- Remediation: Require finite 0 <= Ma < 0.25, matching the checked-in production preflight contract.

### F4 — HIGH — source_hash_match is trusted without verifying source_files

- Blocking: True
- Evidence: 3/3 empty, wrong-hash, or escaping source records were ELIGIBLE; X141 rejected 3/3.
- Remediation: Require a non-empty source_files list, safe repository-relative paths, and recomputed SHA-256 matches before a row can be eligible.

### F5 — MEDIUM — The X135 cost-only legal control encodes the missing-step defect

- Blocking: False
- Evidence: P01 was accepted by X135 and rejected by X141; X141 still accepted 8/8 full-budget legal controls.
- Remediation: Replace the cost-only positive control with full step-time budgets and add invariant tests for minimum steps, Mach range, plan validation, and source hashes.

## 6. Checks not run and overstated claims avoided

- Remote solver execution
- Independent run-length wall-clock validation
- Main-anchor C_T accuracy or stationarity
- Full repository test suite
- Independent second-model review
- Categorical vocabulary audit beyond non-empty string semantics
- Concurrency, permissions, rollback, and large-allocation exhaustion

- No archived or new C_T is claimed accurate or stationary
- No engineering acceptance or independent verification is claimed
- The X135 baseline and current zero-eligible X119 snapshot are preserved

## 7. Error judgment and disposition

The X135 baseline is reproduced, but its strict reference is insufficient: **18/18** predeclared malformed cases were accepted, while X141 rejected **18/18** and accepted **8/8** legal controls.

Physical C_T error against the experimental anchor is **not evaluated** because no solver run was performed; the answer to “within 3%?” is therefore **not evaluated**, not passed.

**REQUEST_CHANGES** — X135's strict reference still accepts under-length or malformed confirmation plans, Mach values outside the production preflight range, and unverified source records; do not use it to promote future confirmation candidates until repaired.

Status: **待独立复核**.
