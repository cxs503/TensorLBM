# X196 — adversarial audit of the X194 prereg-semantic gate

## Scope and reference qualification

- Reviewed X194 commit: `7628b6f942ff3162a088e460f2670b983cf50776`.
- Target: X194 `strict_validate`, which layers semantic/temporal checks over X191 numerical replay.
- Independent reference: exact parsed-object equality with the frozen X191 prereg plus artifact hash cross-checks.
- No SUBOFF solver step, C_T, stationarity assessment, remote job, or GPU is used.
- The experimental resistance anchor is not applicable to this evidence-contract audit.

## Findings

- **HIGH X196-F1** — contradictory non-empty narrative semantics accepted: **4/4**.
- **HIGH X196-F2** — predicted-magnitude leaf/tolerance/key mutations accepted: **3/3**.
- **HIGH X196-F3** — falsification/plan replacements or truncations accepted: **4/4**.
- **HIGH X196-F4** — backdated prereg time identity accepted: **1/1**.
- **INFO X196-F5** — X196 exact binding rejected **12/12** mutations and accepted **4/4** legal controls.

## Mutation campaign

| mutation | X194 accepted | X196 accepted | X196 rejection |
|---|---:|:---:|---|
| prereg_hypothesis_contradicted | True | False | ContractError: prereg.hypothesis: value mismatch |
| prereg_predicted_sign_reversed | True | False | ContractError: prereg.predicted_sign: value mismatch |
| prereg_predicted_magnitude_leaf_changed | True | False | ContractError: prereg.predicted_magnitude.production_equivalence_cases: value mismatch |
| prereg_predicted_magnitude_tolerance_changed | True | False | ContractError: prereg.predicted_magnitude.invariant_tolerance.float64: value mismatch |
| prereg_predicted_magnitude_extra_key | True | False | ContractError: prereg.predicted_magnitude: key set mismatch |
| prereg_distinguishing_experiment_replaced | True | False | ContractError: prereg.distinguishing_experiment: value mismatch |
| prereg_falsification_condition_item_changed | True | False | ContractError: prereg.falsification_condition[0]: value mismatch |
| prereg_falsification_condition_shortened | True | False | ContractError: prereg.falsification_condition: list length mismatch |
| prereg_planned_runs_item_changed | True | False | ContractError: prereg.planned_runs[0]: value mismatch |
| prereg_planned_runs_shortened | True | False | ContractError: prereg.planned_runs: list length mismatch |
| prereg_scope_replaced | True | False | ContractError: prereg.scope: value mismatch |
| prereg_created_at_backdated | True | False | ContractError: prereg.created_at: value mismatch |

## Controls and independent recomputation

- X194 false accepts: **12/12**.
- X196 false accepts: **0/12**.
- Semantics-preserving controls accepted: **4/4**.
- Independent X194 summary/hash recomputation maximum absolute difference: **0.000e+00**.

## Disposition and limits

Request changes to X194 before its strict gate is treated as binding prereg semantics. X196 rejects all 12 predeclared mutations while preserving canonical evidence and four serialization controls. The repair binds the complete parsed prereg object, including predicted-magnitude keys and leaves, list lengths, narrative text, scope and timestamp identity. Deterministic X191 subroutines are memoized without changing X194 validation logic. The audit does not claim an external execution timestamp, solver accuracy, or independent engineering acceptance; those remain outside this static evidence contract. Independent review remains required.

## Reproduce

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x196_x194_semantic_audit.py --run
PYTHONPATH=src python3 tools/suboff_accuracy/x196_x194_semantic_audit.py --check
PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x196_test_x194_semantic_audit.py
```

Status: pending independent review.
