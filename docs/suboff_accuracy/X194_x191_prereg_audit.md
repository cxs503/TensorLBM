# X194 — adversarial audit of the X191 free-slip evidence gate

## Scope and reference qualification

- Target: X191 strict specular free-slip evidence contract and its frozen prereg.
- Independent reference: separately declared D3Q19 stencil with wall-normal reflection only.
- No SUBOFF solver step, C_T, stationarity assessment, remote job, or GPU is used.
- The experimental resistance anchor is not applicable to this evidence-contract audit.

## Findings

- **HIGH X194-F1** — X191 accepts self-consistent prereg hashes without parsing prereg semantics: **9/9** prereg-content mutations falsely accepted.
- **HIGH X194-F2** — X191 accepts invalid/backdated timestamps: **3/3** timestamp mutations falsely accepted.
- **INFO X194-F3** — production operator algebra remains consistent: **24/24** independent cases exact, max abs difference **0.000e+00**.

## Mutation campaign

| mutation | X191 accepted | X194 accepted | X194 rejection |
|---|---:|:---:|---|
| prereg_lane_changed | True | False | ContractError: prereg.lane: expected X191 |
| prereg_kind_changed | True | False | ContractError: prereg.kind: expected audit |
| prereg_target_changed | True | False | ContractError: prereg.target: unexpected audit target |
| prereg_hypothesis_empty | True | False | ContractError: prereg.hypothesis: expected non-empty text |
| prereg_predicted_sign_empty | True | False | ContractError: prereg.predicted_sign: expected non-empty text |
| prereg_predicted_magnitude_empty | True | False | ContractError: prereg.predicted_magnitude: expected a non-empty object |
| prereg_distinguishing_experiment_empty | True | False | ContractError: prereg.distinguishing_experiment: expected non-empty text |
| prereg_falsification_empty | True | False | ContractError: prereg.falsification_condition: expected a non-empty list |
| prereg_planned_runs_empty | True | False | ContractError: prereg.planned_runs: expected a non-empty list |
| prereg_created_at_invalid | True | False | ContractError: prereg.created_at: invalid ISO timestamp |
| evidence_created_at_invalid | True | False | ContractError: evidence.created_at: invalid ISO timestamp |
| evidence_created_at_backdated | True | False | ContractError: evidence.created_at: precedes prereg.created_at |

## Controls and independent replay

- Semantics-preserving controls accepted by X194: **4/4**.
- Independent mirror replay: **24/24** exact; max abs difference **0.000e+00**.

## Disposition and limits

Request changes to X191 before its prereg hash or timestamps are treated as trusted audit evidence. X194 rejects all 12 predeclared mutations while preserving the canonical payload and four legal controls. The numerical operator itself is not falsified. The strict gate layers semantic/temporal checks over X191's numerical replay; deterministic target subroutines are memoized without changing validation logic. The independent replay covers the 24 production mirror-operator cases, not every X120 wrapper path. The temporal check validates declared ISO ordering, not an external wall-clock execution record. Independent review remains required.

## Reproduce

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x194_x191_prereg_audit.py --run
PYTHONPATH=src python3 tools/suboff_accuracy/x194_x191_prereg_audit.py --check
PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x194_test_x191_prereg_audit.py
```

Status: pending independent review.
