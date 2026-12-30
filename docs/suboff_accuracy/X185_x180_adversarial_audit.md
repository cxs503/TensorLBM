# X185 — adversarial audit of the X180 confirmation-budget repair

## 1. Case and reference qualification

Reviewed commit: `999ccd261932333ab622ad04b40e2a8d5761ee89`. The target is the X180 confirmation-budget gate, not a flow solver. The frozen AFF-1 anchor is recomputed from checked-in case and reference data; no experimental value is transcribed from memory. No physical C_T accuracy comparison is made.

## 2. Method

Sixteen single-concept semantic mutations are built from a fully bound X143 control row. Each mutated payload is evaluated by X180 and by the X185 strict gate. The strict gate freezes the complete target anchor, rejects reserved evidence labels and non-REAL extra coverage, requires canonical paths and registered source manifests, binds available run metadata to the budget, includes hardware class in comparability, and forbids a global selection whenever multiple comparability groups exist.

The canonical five-row archive and all eight X143 legal controls are replayed. A separate direct anchor recomputation and mutation-specific predicates check the reported outcomes.

## 3. Results

- X180 false accepts: **16/16**.
- X185 strict rejections: **16/16**.
- Canonical archive accepted with zero eligible rows: **True**.
- X143 legal controls accepted: **8/8**.
- Independent target-anchor maximum relative difference: **0.000e+00**.
- Independent budget-identity maximum relative difference: **0.000e+00**.

| Mutation | Family | X180 selected | X185 strict result | Independent predicate |
|---|---|---|---:|---:|
| M01 — target Re and row/coverage Re rebound consistently to 1e6 | target_anchor | x143_valid_control | PASS | True |
| M02 — target C_T changed while Re stays frozen | target_anchor | x143_valid_control | PASS | True |
| M03 — target_anchor removed | target_anchor | x143_valid_control | PASS | True |
| M04 — lattice REAL value is MOCK | coverage_semantics | x143_valid_control | PASS | True |
| M05 — GEMM REAL value is STUB | coverage_semantics | x143_valid_control | PASS | True |
| M06 — checkpoint REAL value is WITHHELD | coverage_semantics | x143_valid_control | PASS | True |
| M07 — collision REAL value is NOT_SUPPORTED | coverage_semantics | x143_valid_control | PASS | True |
| M08 — wall treatment REAL value is unknown | coverage_semantics | x143_valid_control | PASS | True |
| M09 — extra turbulence coverage dimension is MOCK | coverage_semantics | x143_valid_control | PASS | True |
| M10 — source file substituted with README.md | source_binding | x143_valid_control | PASS | True |
| M11 — same source file duplicated through ./ alias | source_binding | x143_valid_control | PASS | True |
| M12 — row nodes/procs contradict budget | run_metadata | x143_valid_control | PASS | True |
| M13 — row s_per_step contradicts budget | run_metadata | x143_valid_control | PASS | True |
| M14 — CPU and accelerator candidates ranked in one group | selection_comparability | accelerator_candidate | PASS | True |
| M15 — two resolution groups with one uncosted still return a global selection | selection_comparability | l240_costed | PASS | True |
| M16 — measured_steps is zero | run_metadata | x143_valid_control | PASS | True |

### Severity-ranked findings

- **HIGH F1 — Payload target anchor is not frozen**: M01/M02/M03 false-accepted; a consistent Re rebinding selected a candidate.
- **HIGH F2 — REAL coverage accepts reserved evidence labels and extra non-REAL dimensions**: M04-M09 false-accepted.
- **HIGH F3 — Source provenance is not bound to evidence semantics**: M10/M11 false-accepted README substitution and resolved-path alias duplication.
- **HIGH F5 — Selection can cross hardware classes or return a global choice with multiple groups**: M14 selected accelerator in one mixed-hardware group; M15 returned l240 with two groups and cross_resolution_blocked=true.
- **MEDIUM F4 — Run metadata can contradict budget and measured-step records**: M12/M13/M16 false-accepted.

## 4. Figure

The published progress report embeds a mutation-outcome figure. No field cloud is produced because this audit executes zero solver steps and retains no population field.

## 5. Limitations and failure modes

- X185 inherits X180 base budget and protocol arithmetic; its independent contribution is the semantic, provenance, metadata, and selection audit.
- The legal controls are synthetic evidence rows, not physical SUBOFF runs.
- The source-manifest registry is intentionally strict; future evidence rows must be registered explicitly before selection.
- Concurrency, permissions, rollback, and resource-exhaustion behavior were not tested.
- Same-executor limitation: no second model or human review was performed.

## 6. Error judgment and disposition

All **16/16** predeclared mutations match the audit expectation. The independent numeric maximum relative difference is **0.000e+00**, below the frozen `1e-12` threshold. This is an evidence-integrity result, not a physical accuracy result; the `<3%` physical-error question is not applicable.

Disposition: **REQUEST_CHANGES** to X180 before its selection output is used in SP1. Status: **待独立复核**.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x185_x180_adversarial_audit.py
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x185_x180_adversarial_audit.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x185_test_x180_adversarial_audit.py
```
