# X229 experiment plan — numeric-lexical audit of X223

## Decision and alternatives

- **Decision:** determine whether X223's strict JSON evidence checker can accept mathematically different nonzero decimal tokens that round to the same binary64 value, and whether a Decimal-preserving companion gate closes that gap without rejecting legal serializations.
- **Alternative A (null):** X223 is lossless for the audited nonzero fields; the proposed mutations should be rejected.
- **Alternative B (target defect):** X223 compares only binary64 values; all 12 predeclared precision-loss mutations are accepted.
- **Alternative C (over-rejection risk):** a Decimal-preserving gate rejects legal JSON formatting or mathematically equal alternate tokens.

## Hypothesis and outcome metrics

- Hypothesis: X223 accepts 12/12 mutations; X229 rejects 12/12 while accepting the canonical artifact, 6/6 legal serialization controls, and 4/4 exact-equality lexical controls.
- Unit of analysis: one single-field JSON token mutation in the canonical X219 evidence artifact.
- Primary metric: count of false accepts by X223 and false accepts by X229.
- Secondary metrics: legal-control acceptance, exact-equality-control acceptance, strict-loader rejection, target/source hash binding, deterministic replay.

## Baseline and control

- Baseline: canonical X219 result rendered by X223's deterministic JSON and Markdown renderers.
- Positive control: the unmodified canonical artifact must be accepted by both gates.
- Legal controls: sorted keys, compact JSON, four-space indentation, ASCII escapes, and an extra trailing newline.
- Exact-equality controls: exponent or trailing-zero tokens whose Decimal values equal the canonical Decimal values.

## Predeclared thresholds and stopping rule

- X223 false accepts: exactly 12/12.
- X229 mutation rejections: exactly 12/12.
- X229 legal serialization accepts: exactly 6/6.
- X229 exact-equality accepts: exactly 4/4.
- X229 strict-loader rejections: exactly 7/7; signed-zero evidence mutation rejected by both gates.
- Stop after one deterministic static campaign and its pytest replay; no threshold tuning after observing results.
- Falsify the hypothesis if any predeclared count differs.

## Variables and confounders

- Changed variable: one float token at one predeclared path.
- Controlled variables: all other JSON bytes, Markdown bytes, expected result object, parser version, and comparison implementation.
- Confounders checked explicitly: duplicate keys, non-finite constants, overflow, underflow, signed zero, JSON formatting, Unicode escaping, and mathematically equal alternate tokens.
- No physical solver, grid, time-step, or hardware variable is involved.

## Repetition rationale

- The audit is deterministic and exhaustive over the predeclared 3 fields × 4 tokens; repeating identical runs adds no statistical information.
- pytest replays each mutation and control independently to guard implementation and test coupling.
- A second `--check` run under optimized Python verifies that behavior does not depend on assertions.

## Environment and analysis

- Environment: repository Python environment with the checked-in X219/X223 sources; no network, solver, or remote job.
- Analysis: exact Decimal equality labels the mutations; binary64 equality confirms the target ambiguity; status counts are aggregated without averaging.
- Raw evidence: deterministic JSON and Markdown outputs plus pytest logs and a verification manifest.

## Safety and resource limits

- 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours.
- Only small local JSON parsing and comparison; no production service or credential access.
- No existing source file or test assertion is modified.

## Interpretation limits

- The audit establishes an evidence-integrity defect and a companion repair proposal; it does not establish physical C_T accuracy, grid convergence, or engineering acceptance.
- Same-executor review is not independent model-family verification.
- `<3%` versus experiment is not evaluated because no physical resistance coefficient is computed.
