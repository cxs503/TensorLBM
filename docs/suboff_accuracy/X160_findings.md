# X160 findings — independent adversarial audit of the X157 strict evidence gate

## 2026-12-30T07:58:00Z — predeclared gate mutations reproduced

- Scope: read-only reconstruction of the merged X157 validator and evidence checker plus deterministic mutation replay against archived X48/X150/X153 evidence; 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours.
- Target commit: `9bc1e908241c74c92b37922878724eec919afad9`; code, tests, preregistration, JSON evidence, and Markdown evidence are hash-pinned by `x160_x157_strict_gate_audit.py`.
- Preregistration: `X160_prereg.json`; 15 invalid mutations, 9 legal controls, thresholds, and falsification conditions were frozen before the recorded campaign.
- Confirmed: X157 false-accepted **15/15** invalid mutations with **0** uncaught crashes. The accepted defects comprise five caller-injected canonical-reference bypasses, five evidence type coercions, and five preregistration semantic drifts.
- Confirmed: the X160 strict wrapper rejected **15/15** invalid mutations, accepted the original X157 evidence **1/1**, and accepted **9/9** legal case controls.
- Regression: X160 pytest **68 passed**; combined X157+X160 pytest **133 passed**.
- Interpretation: X157 closes the X153 mutations it originally tested but remains fail-open along three independent high-impact paths. No physical C_T accuracy, stationarity, or engineering-usability claim is made.
- Disposition: **request changes** to X157; pending independent review.

## Severity-ranked findings

### X160-F1 — major — caller-supplied canonical reference bypass

`X157.strict_validate_case` accepts an optional `canonical_case`. When the mutated case itself is passed as that argument, summary and embedded-check comparisons become self-comparisons. All five predeclared summary/check injections are accepted through this path even though the normal X157 path rejects 5/5.

Remediation: remove the public escape hatch or ignore caller-provided canonical cases and always derive the reference from the pinned target commit and archived source.

### X160-F2 — major — evidence type coercion

`X157.check_evidence` compares parsed JSON with ordinary Python equality. Changing `14` to `14.0`, `0` to `False`, or `False` to `0` leaves equality true. All five predeclared type coercions are accepted by X157 and rejected by the X160 recursive type-strict comparator.

Remediation: compare evidence recursively with exact scalar types while remaining insensitive to JSON object key order.

### X160-F3 — major — preregistration semantic drift

`X157` hashes the current preregistration file but does not pin the registered prediction or validate its semantics. After replacing the lane, kind/target, hypothesis, prediction fields, or UTC timestamp and regenerating evidence, X157 `--check` remains successful for all five predeclared drifts.

Remediation: pin the committed preregistration hash and validate lane, kind, target, hypothesis, prediction fields, planned runs, and UTC timestamp before accepting evidence.

### X160-F4 — info — legal regression retained

The original X157 evidence and all nine legal case controls remain accepted by X160. The stricter wrapper also pins the archived reference and source case, rejecting forged inputs without changing the physical coefficient migration.

## Ledger record (local copy)

The worker contract permits writes only inside the worktree, so this row is retained here rather than appended to the shared external ledger.

```json
{"lane":"X160","run_id":"x160_static_mutation_audit_v1","source_path":"docs/suboff_accuracy/X160_x157_strict_gate_audit.json","hull_cells_L":null,"cells_total":null,"levels":null,"Re":null,"Ma":null,"collision":null,"wall_treatment":null,"domain_Lf":null,"viscosity_floor":null,"steps":0,"flow_through":null,"C_T":null,"C_T_ref":0.0031420662705313055,"rel_err":null,"stationary":"not_applicable_static_audit","ci95_pct":null,"batch":"local static","hardware":"generic CPU runner","procs":1,"s_per_step":null,"wall_s":null,"job_id":null,"prereg_before_run":true,"date":"2026-12-30T07:58:00Z","note":"X157 false-accepted 15/15 predeclared mutations; X160 rejected 15/15, accepted original evidence 1/1 and legal controls 9/9; X160 pytest 68 passed; combined X157+X160 pytest 133 passed; 0 solver steps and 0 remote jobs."}
```

## Checks not run

- No flow-solver step or new force history was produced.
- Stationarity and the frozen three-part statistical gate were not assessed.
- No physical C_T error against the SUBOFF experiment was evaluated.
- No different-model or human review was performed; the reviewer shares the author's model family.
- No concurrency, permissions, rollback, or resource-exhaustion test was performed.
- The original text force files are not present in this repository snapshot; source hashes are compared between archived transcriptions.

## 2026-12-30T08:01:52.546044+00:00 — progress report receipt

Paper-level report **40143** was published and read back with `status=published`, `mission_id=36602`, `scenario_key=suboff`, all six required sections, and one embedded PNG figure (10565 bytes; payload 19730 bytes). The report explicitly states that no solver field or physical C_T was produced and that the physical `<3%` question is not applicable to this static gate audit.
