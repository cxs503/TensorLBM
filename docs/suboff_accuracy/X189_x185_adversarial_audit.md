# X189 — adversarial audit of the X185 confirmation-budget strict gate

## 1. Case and reference qualification

Reviewed commit: `abf6d81686afc46c70ba8869c0e942e500c126a2`. The target is the X185 evidence gate, not a flow solver. The frozen AFF-1 anchor is recomputed directly from checked-in case and reference data; no experimental value is transcribed from memory. No physical C_T accuracy comparison is made.

## 2. Method

Ten single-concept mutations are built from a fully bound X143 control row. Each mutated payload is evaluated by X185 and by an independently implemented X189 gate. X189 registers synthetic row ids, validates extra coverage semantics and exact plan/item schemas, binds measured and repeat counts, rejects reserved hardware labels, binds the reviewed commit, and blocks selection when any same-group eligible row lacks node_hours.

The canonical five-row archive and all eight X143 legal controls are replayed. A separate direct anchor recomputation and mutation-specific predicates check the reported outcomes.

## 3. Results

- X185 false accepts: **10/10**.
- X189 strict rejections: **10/10**.
- Canonical archive accepted with zero eligible rows: **True**.
- X143 legal controls accepted: **8/8**.
- Independent target-anchor maximum relative difference: **0.000e+00**.
- Independent budget-identity maximum relative difference: **0.000e+00**.

| Mutation | Family | X185 selected | X189 result | Independent predicate |
|---|---|---|---:|---:|
| M01 — unregistered row id uses the synthetic-source fallback | identity_registry | forged_candidate | REJECTED | True |
| M02 — extra REAL coverage dimension carries reserved value MOCK | extra_coverage_semantics | x143_valid_control | REJECTED | True |
| M03 — extra REAL coverage dimension carries a boolean value | extra_coverage_semantics | x143_valid_control | REJECTED | True |
| M04 — measured_steps differs from budget steps by one | run_metadata_binding | x143_valid_control | REJECTED | True |
| M05 — n_repeats differs from completed_runs | run_metadata_binding | x143_valid_control | REJECTED | True |
| M06 — hardware_class uses reserved not_applicable label | categorical_semantics | x143_valid_control | REJECTED | True |
| M07 — protocol_plan adds an unregistered stationary claim | exact_plan_schema | x143_valid_control | REJECTED | True |
| M08 — top-level reviewed_commit is rebound to a false commit | commit_identity | x143_valid_control | REJECTED | True |
| M09 — coverage item adds an unregistered evidence_level field | exact_coverage_schema | x143_valid_control | REJECTED | True |
| M10 — same-group uncosted row does not block selection of a costed row | selection_cost_completeness | x143_valid_control | REJECTED | True |

### Severity-ranked findings

- **HIGH F1 — Unregistered row ids are silently treated as synthetic controls**: M01 renamed a valid row to forged_candidate; X185 still selected it through the synthetic-source fallback.
- **HIGH F2 — An incomplete same-group cost set does not block cheapest-path selection**: M10 added an eligible row without node_hours; X185 still selected the costed row.
- **MEDIUM F3 — Extra coverage values are not semantically validated**: M02/M03 reserved and boolean extra coverage values were selected by X185.
- **MEDIUM F4 — Measured-step and repeat counts are not bound to the budget and completed runs**: M04/M05 contradictory counts were selected by X185.
- **MEDIUM F5 — Plan and coverage item schemas accept unregistered claim fields**: M07/M09 stationary and evidence_level fields were selected by X185.
- **MEDIUM F6 — Reserved hardware-class labels remain eligible**: M06 hardware_class=not_applicable was selected by X185.
- **MEDIUM F7 — Top-level reviewed_commit is not bound to the audited target**: M08 false reviewed_commit was preserved while X185 selected the row.

## 4. Figure

The progress report embeds a mutation-outcome figure. No field cloud is produced because this audit executes zero solver steps and retains no population field.

## 5. Limitations and failure modes

- X189 inherits X180 base budget/protocol arithmetic and independently audits the X185 semantic and selection additions.
- The legal controls are synthetic evidence rows, not physical SUBOFF runs.
- Missing optional hardware_class remains accepted for backward compatibility with the X143 controls; explicit reserved labels are rejected.
- Concurrency, permissions, rollback, and resource-exhaustion behavior were not tested.
- Same-executor limitation: no second model or human review was performed.

## 6. Error judgment and disposition

All **10/10** predeclared mutations match the audit expectation. The independent numeric maximum relative difference is **0.000e+00**, below the frozen `1e-12` threshold. This is an evidence-integrity result, not a physical accuracy result; the `<3%` physical-error question is not applicable.

Disposition: **REQUEST_CHANGES** to X185 before its selection output is used in SP1. Status: **pending independent review**.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x189_x185_adversarial_audit.py
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x189_x185_adversarial_audit.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x189_test_x185_adversarial_audit.py
```
