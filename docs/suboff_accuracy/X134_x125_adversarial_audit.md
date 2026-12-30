# X134 — adversarial audit of the X125 strict confirmation-budget reference

**Disposition:** `REQUEST_CHANGES`. Target gate pass: **False**; X134 strict reference pass: **True**.

## 1. Case and contract

- Reviewed X125 commit: `3ea686e9c9952999ab5340d4e6748b35c1973086`.
- Contract: a strict reference must reject physically inconsistent FTT plans, malformed budgets/coverage, and row/coverage mismatches before a future confirmation candidate can be promoted.
- Frozen thresholds are unchanged: warm-up ≥2 FTT, sample window ≥20%, ≥8 complete sampled FTT blocks, total flow-through ≥10; selection requires all eight coverage dimensions REAL and Re matched to the AFF-1 anchor.

## 2. Method and independence

- Reconstructed the five X119 evidence rows from checked-in JSON, verified every source hash, and independently recomputed four budget identities.
- Replayed the exact X125 public functions on 35 predeclared single-variable counterexamples and seven legal controls.
- Implemented a separate Decimal/type-strict reference; it does not call X125 validation helpers.
- No solver steps, remote jobs, GPU jobs, or physical C_T accuracy evaluation.
- Independence limitation: same executor and working-tree context; no second model or human reviewer repeated this audit.

## 3. Baseline reproduction

| metric | result |
|---|---:|
| evidence rows reproduced | 5/5 |
| budget rows reproduced | 4/4 |
| maximum budget relative difference | 0.000e+00 |
| X125 committed artifact reproduced | True |
| current zero-eligible snapshot reproduced | True |

## 4. Counterexamples and controls

- X125 false accepts: **31/35**.
- X125 untyped exceptions: **4/35**.
- X125 total defects: **35/35**.
- X134 strict reference rejections: **35/35**.
- Legal controls accepted by X125: **7/7**; by X134: **7/7**.

| case | kind | mutation | X125 | X134 reference |
|---|---|---|---|---|
| P01 | plan | FTT=1 instead of physical 24000 | ACCEPT | REJECT:steps_per_flow_through is inconsistent with L, u_in, and nx_over_l |
| P02 | plan | FTT=23999 instead of physical 24000 | ACCEPT | REJECT:steps_per_flow_through is inconsistent with L, u_in, and nx_over_l |
| P03 | plan | FTT=24001 instead of physical 24000 | ACCEPT | REJECT:steps_per_flow_through is inconsistent with L, u_in, and nx_over_l |
| P04 | plan | L changed to 120 while FTT remains 24000 | ACCEPT | REJECT:steps_per_flow_through is inconsistent with L, u_in, and nx_over_l |
| P05 | plan | u_in changed to 0.03 while FTT remains 24000 | ACCEPT | REJECT:steps_per_flow_through is inconsistent with L, u_in, and nx_over_l |
| P06 | plan | nx_over_l changed to 3 while FTT remains 24000 | ACCEPT | REJECT:steps_per_flow_through is inconsistent with L, u_in, and nx_over_l |
| P07 | plan | huge finite geometry with FTT=1 | ACCEPT | REJECT:steps_per_flow_through is inconsistent with L, u_in, and nx_over_l |
| P08 | plan | huge integer FTT causes float overflow | EXCEPTION:OverflowError | REJECT:steps_per_flow_through is inconsistent with L, u_in, and nx_over_l |
| P09 | plan | huge warm-up flow count causes ceil overflow | EXCEPTION:OverflowError | REJECT:warmup steps are inconsistent with flow-through counts |
| S01 | selection | empty budget object | ELIGIBLE | WITHHELD |
| S02 | selection | budget is a list | ELIGIBLE | WITHHELD |
| S03 | selection | negative wall_h | ELIGIBLE | WITHHELD |
| S04 | selection | NaN wall_h | ELIGIBLE | WITHHELD |
| S05 | selection | boolean wall_h | ELIGIBLE | WITHHELD |
| S06 | selection | string wall_h | ELIGIBLE | WITHHELD |
| S07 | selection | zero wall_h | ELIGIBLE | WITHHELD |
| S08 | selection | negative node_hours | ELIGIBLE | WITHHELD |
| S09 | selection | zero budget steps | ELIGIBLE | WITHHELD |
| S10 | selection | NaN s_per_step | ELIGIBLE | WITHHELD |
| S11 | selection | negative wall_s | ELIGIBLE | WITHHELD |
| S12 | selection | NaN Mach value | ELIGIBLE | WITHHELD |
| S13 | selection | infinite Mach value | ELIGIBLE | WITHHELD |
| S14 | selection | boolean Mach value | ELIGIBLE | WITHHELD |
| S15 | selection | string Mach value | ELIGIBLE | WITHHELD |
| S16 | selection | lattice value is an object | ELIGIBLE | WITHHELD |
| S17 | selection | empty collision string | ELIGIBLE | WITHHELD |
| S18 | selection | wall-treatment value is a list | ELIGIBLE | WITHHELD |
| S19 | selection | NaN GEMM value | ELIGIBLE | WITHHELD |
| S20 | selection | coverage L differs from row L | ELIGIBLE | WITHHELD |
| S21 | selection | row Re differs from coverage Re | ELIGIBLE | WITHHELD |
| S22 | selection | row L differs from coverage L | ELIGIBLE | WITHHELD |
| S23 | selection | boolean row L | ELIGIBLE | WITHHELD |
| S24 | selection | NaN row Re | ELIGIBLE | WITHHELD |
| S25 | selection | unhashable budget grade | EXCEPTION:TypeError | WITHHELD |
| S26 | selection | coverage is a list | EXCEPTION:AttributeError | WITHHELD |

| control | kind | description | X125 accepted | X134 accepted |
|---|---|---|---:|---:|
| C01 | plan | valid L=240 minimum plan | True | True |
| C02 | plan | valid L=120 minimum plan | True | True |
| C03 | plan | valid L=240 twenty-flow plan | True | True |
| C04 | selection | valid numeric coverage row | True | True |
| C05 | selection | valid string coverage row | True | True |
| C06 | selection | valid row with optional costs null | True | True |
| C07 | selection | valid row with zero Mach | True | True |

## 5. Severity-ranked findings

### F1 — HIGH — Strict plan validator never recomputes physical flow-through steps

- Blocking: True
- Evidence: 9/9 plan probes were accepted or raised untyped overflow: P01, P02, P03, P04, P05, P06, P07, P08, P09.
- Remediation: Recompute FTT from L, nx_over_l, and u_in with exact decimal arithmetic and require steps_per_flow_through to equal it before checking step-count algebra.

### F2 — HIGH — Selection gate ignores the budget object's schema and numeric values

- Blocking: True
- Evidence: S01-S11: empty/list budgets and negative, zero, NaN, boolean, or string cost fields all returned ELIGIBLE.
- Remediation: Require a budget object with positive finite wall_h; validate optional node_hours, rank_hours, steps, s_per_step, and wall_s when present.

### F3 — HIGH — REAL coverage values are not type-checked

- Blocking: True
- Evidence: S12-S19: NaN/Inf/bool/string Mach and object/list/empty/NaN categorical values all returned ELIGIBLE.
- Remediation: Require finite numeric Mach and either a non-empty string or finite real categorical value; reject booleans and containers explicitly.

### F4 — HIGH — Row L and Re are not bound to coverage L and Re

- Blocking: True
- Evidence: S20-S24: mismatched, boolean, or NaN row identifiers returned ELIGIBLE.
- Remediation: Require positive finite row L/Re, equality between row and coverage values, and coverage Re equal to the frozen target Re.

### F5 — MEDIUM — Malformed numeric and container inputs escape as untyped exceptions

- Blocking: True
- Evidence: P08-P09 raised OverflowError; S25 raised TypeError; S26 raised AttributeError instead of a typed rejection/status.
- Remediation: Normalize all invalid plan inputs to ValueError and all invalid selection inputs to WITHHELD/NOT_SUPPORTED; add boundary tests for huge integers and unhashable containers.

### F6 — MEDIUM — Existing X125 tests do not assert the missing strict-gate invariants

- Blocking: False
- Evidence: The 66-test X125 suite passes while all predeclared X134 probes expose defects; its synthetic coverage helper uses numeric placeholders for every dimension.
- Remediation: Add invariant tests for physical FTT, budget schema, coverage value types, row/coverage binding, and typed failure behavior rather than only replaying the original nine probes.

## 6. Checks not run and overstated claims avoided

- Remote solver execution
- Independent run-length wall-clock validation
- Main-anchor C_T accuracy or stationarity
- Same-batch Ma/lattice/GEMM/checkpoint factorial sweep
- Full repository test suite
- Independent second-model review
- Concurrency, permissions, rollback, and large-allocation exhaustion

- No archived or new C_T is claimed accurate or stationary
- No engineering acceptance or independent verification is claimed
- The current X119 zero-eligible snapshot is preserved

## 7. Error judgment and disposition

The ordinary X125 baseline is reproduced, but the strict gate is not sufficient: **35/35** predeclared malformed cases were accepted or escaped as untyped exceptions, while the independent reference rejected **35/35** and accepted **7/7** legal controls.

Physical C_T error against the experimental anchor is **not evaluated** because no solver run was performed; the answer to “within 3%?” is therefore **not evaluated**, not passed.

**REQUEST_CHANGES** — X125's strict reference still fails open on physical-FTT, budget-schema, coverage-type, and row-binding counterexamples; do not use it to promote future confirmation candidates until repaired.

Status: **待独立复核**.
