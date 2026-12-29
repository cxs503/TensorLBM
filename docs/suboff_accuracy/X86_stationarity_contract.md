# X86 - X59 stationarity protocol-contract audit

## Scope and method

X86 executes X59 as an unchanged audit target and compares it with a separate strict contract path. The strict path rejects non-protocol parameter overrides and non-real samples, and counts complete flow-through blocks from the decimal value supplied by the caller without an absolute boundary tolerance. The audit replays the 13 X59 synthetic cases, four archived benchmark series, four targeted counterexamples, and an invalid-call battery. It runs no solver steps and requests no remote compute.

## Baseline reproduction

- X59 expectation matches: **13/13**.
- X86 expectation matches: **13/13**.
- X59/X86 classification agreements: **13/13**.
- Maximum shared numeric relative difference: **0**.

## Severity-ranked findings

### X86-F1 - high: Protocol overrides can pass while protocol-named boolean fields still report true

Likelihood: high when callers expose or forward the optional parameters. Affected scope: any downstream consumer of the protocol-named boolean fields.

2 complete blocks and 200% trend yield X59 stationary=true when min_blocks and thresholds are weakened; item2 still reports the frozen 2%/1% contract as true.

Remediation: Reject non-default protocol parameters in any frozen-protocol gate, or rename and bind every output field to the actual thresholds.

### X86-F2 - high: Boolean and numeric-string C_T series are coerced and reported stationary

Likelihood: medium for untyped JSON, CSV, or configuration ingestion. Affected scope: any C_T series loaded from an external text or object source.

X59 accepts 12 boolean samples and 12 numeric-string samples as stationary; both are non-real C_T evidence.

Remediation: Require a one-dimensional real numeric dtype and reject booleans, strings, complex values, masked values, and non-finite samples before conversion.

### X86-F3 - medium: Absolute block-count tolerance can invent an eighth complete FTT block

Likelihood: low; requires an FTT within the absolute tolerance of a block boundary. Affected scope: near-boundary FTT values only, but the effect changes the frozen 8-block gate.

For FTT=10.0000000000001 and 80 post-warm-up samples, exact decimal floor is 7; X59 reports 8 and stationary=true.

Remediation: Use an exact decimal or rational boundary rule and disclose the discrete mapping; do not use an absolute tolerance that can change the block count.

## Counterexample evidence

| finding | case | X59 stationary | X59 blocks | X86 result | contract holds |
|---|---|---:|---:|---|---:|
| X86-F1 | weakened_protocol_2blocks_trend200 | True | 2 | rejected:StationarityContractError | True |
| X86-F2 | boolean_ct_series | True | 10 | rejected:StationarityContractError | True |
| X86-F2 | numeric_string_ct_series | True | 10 | rejected:StationarityContractError | True |
| X86-F3 | near_integer_ftt_80_samples | True | 8 | not_stationary | True |

X59 false passes reproduced: **4/4** across **3** defect classes.
X86 invalid-call rejections: **18/18**; false accepts: **0**.

## Archived benchmark cross-check

- X59/X86 classification agreements: **4/4**.
- X86/X46 classification agreements: **4/4**.
- Strict stationary: **0**; not stationary: **4**.

## Interpretation and limits

- No flow-solver step, physical C_T accuracy, grid-convergence, or experimental comparison is claimed.
- The Student-t quantile is reused from X59 after consistency checks; this audit targets the protocol contract and boundary semantics, not a new special-function implementation.
- The decimal boundary rule is an explicit fail-closed interpretation of the supplied floating-point value.
- Same-agent implementation and execution; independent review remains pending.

Disposition: **request_changes_to_x59_before_production_use; x86_pending_independent_review**.
