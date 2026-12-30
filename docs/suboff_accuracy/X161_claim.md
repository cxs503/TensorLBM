# X161 claim — audit of the X157 strict evidence gate

## Concrete task

Audit the merged X157 `check_evidence` and `strict_validate_case` implementations. Reproduce JSON boolean/integer, integer/float, and signed-zero type coercion, then test whether a caller can inject `canonical_case=变异本体` to bypass summary and embedded-check semantics. Deliver an X161 fail-closed evidence checker and canonical-source binding gate without modifying X157 or existing tests.

## Why this is worth doing

X157 repaired 14 semantic false accepts in X153, but its evidence check uses Python dictionary equality, where `True == 1`, `0 == False`, and `14 == 14.0`. Its public case validator also trusts a caller-supplied `canonical_case`. Either path can admit internally inconsistent evidence into the SUBOFF resistance error budget.

## Deduplication sources checked

- Theme claim ledger: recent 60 entries and the latest 40-task list were inspected. X159 audits X153; X160 audits X158; neither audits X157.
- Shared hypothesis, findings, preregistration, and ledger stores were searched for `X161/x161`; the lane was unused.
- Repository history: the latest 30 commits were inspected. X157 merged at `9bc1e908241c74c92b37922878724eec919afad9`; no later merged commit audits its evidence or canonical-case gate.
- Open pull requests: the only open pull request was a governance index and did not implement or audit this gate.
- Increment: first adversarial audit of X157 evidence type strictness and canonical-case authority.

## Preregistered acceptance and observed outcome

The preregistration predicted 11/11 predeclared evidence type false accepts and 7/14 canonical-injection false accepts. Observation falsified those magnitudes:

- Predeclared evidence suite: X157 false-accepted **9/11**; X161 rejected **11/11**.
- Predeclared canonical-injection suite: X157 false-accepted **6/14**; X161 rejected **14/14**.
- Legal serialization controls: X161 accepted **4/4**.
- Post-observation supplementary probes: X157 false-accepted **2/2** `scope.node_hours` type coercions and **2/2** additional missing-summary-field injections; X161 rejected all four.

The two evidence mismatches came from targeting nonexistent `summary.node_hours` keys, which added unknown keys and were correctly rejected. The injection mismatch came from X157's explicit rejection of missing `ct_over_cd_scaled_error`. The original predictions and mutation list were not rewritten; supplementary probes are labeled exploratory.

## Verification

- X161 pytest: **57 passed, 0 failed, 0 skipped**.
- Combined X157+X161 pytest: **122 passed, 0 failed, 0 skipped**.
- X161 `--check-evidence`: rc **0**.
- X161 `--check-target`: rc **1**, with `x157_false_accept_reproduced=true` as expected.
- Strict site scan: all added files returned `[]`.

## Budget and limits

Static arithmetic and pytest only: 0 solver steps, 0 remote jobs, 0 GPU jobs, and 0 node-hours. No physical C_T accuracy, stationarity, engineering usability, concurrency, permissions, rollback, resource-exhaustion, full-suite, or different-model/human review was performed. Status: **待独立复核**.
