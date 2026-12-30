# X143 — adversarial audit of the X141 strict confirmation-candidate reference

**Disposition:** `REQUEST_CHANGES`. X141 false accepts: **8**; false rejections: **5**; X143 reference pass: **True**.

## 1. Case and contract

- Reviewed X141 commit: `36477a6bd19a2869db0b2f9fe5f4980847977a70`.
- Contract: a strict confirmation candidate must carry a protocol plan bound to the recorded run, satisfy the frozen warm-up/sample/block rules, and derive flow-through steps from the actual rounded production grid.
- The experimental C_T anchor and the 5-percent main gate are unchanged; this audit does not alter the SUBOFF accuracy standard.

## 2. Method and independence

- Rebuilt X141's committed audit and reproduced its 18 X135 counterexamples and eight legal controls.
- Applied 13 predeclared single-concept mutations and compared X141 with a separate Decimal/grid-based reference.
- No X141 validation helper is called by the X143 reference; target helpers are used only to construct reproducible counterexamples.

## 3. Baseline reproduction

| metric | reproduced |
|---|---:|
| X141 committed artifact | True |
| X141 false accepts | 18/18 |
| X141 legal controls | 8/8 |

## 4. Counterexamples and controls

- X141 false accepts: **8/13**.
- X141 false rejections: **5/13**.
- X143 reference correct: **13/13**.
- Legal controls accepted by X141: **8/8**; by X143: **8/8**.

| case | family | mutation | expected | X141 | X143 reference |
|---|---|---|---|---|---|
| P01 | plan_presence_binding | protocol_plan is absent | WITHHELD | ELIGIBLE | WITHHELD |
| P02 | plan_presence_binding | protocol_plan is absent and row warm is zero | WITHHELD | ELIGIBLE | WITHHELD |
| P03 | plan_presence_binding | protocol_plan is absent and row u_in contradicts the default | WITHHELD | ELIGIBLE | WITHHELD |
| P04 | plan_presence_binding | row warm is zero while protocol_plan requires two flow-throughs | WITHHELD | ELIGIBLE | WITHHELD |
| P05 | plan_presence_binding | row u_in contradicts protocol_plan | WITHHELD | ELIGIBLE | WITHHELD |
| P06 | plan_presence_binding | row nx_over_l contradicts protocol_plan and the production domain | WITHHELD | ELIGIBLE | WITHHELD |
| S01 | sample_window | 20 total flow-throughs, 12 warm-up, 8 sampled blocks (40 percent sample window) | ELIGIBLE | WITHHELD | ELIGIBLE |
| S02 | sample_window | 20 total flow-throughs, 11 warm-up, 9 sampled blocks (45 percent sample window) | ELIGIBLE | WITHHELD | ELIGIBLE |
| S03 | sample_window | 20 total flow-throughs, 10 warm-up, 10 sampled blocks (50 percent sample window) | ELIGIBLE | WITHHELD | ELIGIBLE |
| G01 | grid_flow_through | L=0.3 uses continuous 6L FTT=30 instead of rounded-grid FTT=34 | WITHHELD | ELIGIBLE | WITHHELD |
| G02 | grid_flow_through | L=240.1 uses continuous 6L FTT=24010 instead of rounded-grid FTT=24017 | WITHHELD | ELIGIBLE | WITHHELD |
| G03 | grid_flow_through | L=0.3 corrected rounded-grid FTT=34 plan | ELIGIBLE | WITHHELD | ELIGIBLE |
| G04 | grid_flow_through | L=240.1 corrected rounded-grid FTT=24017 plan | ELIGIBLE | WITHHELD | ELIGIBLE |

| control | description | X141 accepted | X143 accepted |
|---|---|---:|---:|
| L01 | L=240 exact ten-flow-through minimum with bound run metadata | True | True |
| L02 | L=120 exact ten-flow-through minimum | True | True |
| L03 | zero Mach | True | True |
| L04 | Mach 0.249 below the exclusive limit | True | True |
| L05 | smallk GEMM backend | True | True |
| L06 | BGK collision | True | True |
| L07 | bounce-back wall treatment | True | True |
| L08 | 20 total flow-throughs with two warm-up and 18 sampled | True | True |

## 5. Severity-ranked findings

### F1 — HIGH — Protocol plans are optional and are not bound to run metadata

- Blocking: True
- Evidence: 6/6 missing or contradictory plan/run rows were ELIGIBLE; X143 rejected 6/6. X141's own no-plan legal control is therefore not protocol-complete.
- Remediation: Require protocol_plan plus top-level u_in, nx_over_l, warm, and sample_steps; recompute and bind every plan field before selection.

### F2 — MEDIUM — The 20-percent sampling-window rule is implemented as an 80-percent minimum

- Blocking: True
- Evidence: 3/3 protocol-valid 40–50 percent sample windows were WITHHELD; X143 accepted 3/3.
- Remediation: Use the frozen sample-window minimum of 20 percent while retaining the separate eight-complete-block and two-flow-through warm-up checks.

### F3 — MEDIUM — Flow-through steps use continuous 6L instead of the rounded production grid

- Blocking: True
- Evidence: X141 false-accepted 2/4 continuous-L plans and false-rejected 2/4 corrected rounded-grid plans; X143 classified 4/4 correctly.
- Remediation: Compute streamwise cells with the production rounding rule, then derive FTT from that integer cell count and the recorded inlet speed.

### F4 — MEDIUM — The existing positive-control catalogue encodes the missing-plan defect

- Blocking: False
- Evidence: X141 control L01 has no protocol_plan; X143's replacement controls bind all run metadata and both gates accept 8/8.
- Remediation: Replace no-plan positive controls with fully bound plans and add false-rejection tests for legal longer sampling windows and non-integer L grids.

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
- No remote compute or physical solver validation is claimed

## 7. Error judgment and disposition

X141's baseline is reproduced, but the gate is not strict: **8/13** malformed rows were accepted and **5/13** valid rows were rejected. X143 classified **13/13** correctly and accepted **8/8** legal controls.

Physical C_T error against the experimental anchor is **not evaluated** because no solver run was performed; the answer to “within 3%?” is therefore **not evaluated**, not passed.

**REQUEST_CHANGES** — X141 still promotes rows without a run-bound protocol plan, rejects protocol-valid longer sampling windows, and miscomputes flow-through steps for non-integer L; do not use it as a strict confirmation-candidate gate until repaired.

Status: **待独立复核**.
