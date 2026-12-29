# X92 - adversarial audit of the X86 stationarity contract

## Scope and method

X92 executes X86 unchanged and compares it with a corrected reference path. The reference path inspects original sequence elements before NumPy dtype promotion and recomputes the second-half fitted slope times the full post-warm-up sampling-window length. The audit replays the 13 X59/X86 baseline cases, four archived benchmark series, five targeted counterexamples/controls, and the 18 X86 invalid calls. It runs no solver steps and requests no remote compute.

## Baseline reproduction

- X86 expectation matches: **13/13**.
- X92 expectation matches: **13/13**.
- X86/X92 classification agreements: **13/13**.

## Severity-ranked findings

### X92-F1 - high: Mixed boolean samples bypass X86 dtype validation through NumPy promotion

Likelihood: medium for mixed JSON/CSV/object ingestion. Affected scope: any caller passing a Python sequence with mixed boolean and real C_T samples.

A 24-sample series with True in the warm-up and 0.003142 elsewhere is accepted by X86 and reported stationary; X92 rejects it before NumPy conversion.

Remediation: Inspect original sequence elements before np.asarray, or require a numeric ndarray created under an explicit validated ingestion path.

### X92-F2 - high: X86 multiplies the second-half slope by the half-window length

Likelihood: high for any nonzero second-half trend near the threshold. Affected scope: the protocol trend item and the protocol-named item2 boolean.

The predeclared ramp has X86 trend_pct=0.8% and stationary=true; the same fitted slope times the full 16-step window is 1.6%, so X92 reports not_stationary.

Remediation: Multiply the second-half fitted slope by len(post_warmup_window), and bind the output field name to that definition.

## Counterexample evidence

| finding | case | X86 | X86 trend % | X92 | X92 trend % | contract holds |
|---|---|---|---:|---|---:|---:|
| X92-F1 | mixed_bool_float_warmup | stationary | 0.0 | rejected:StationarityContractError | null | True |
| X92-F1 | mixed_numpy_bool_float_warmup | stationary | 0.0 | rejected:StationarityContractError | null | True |
| X92-F1 | mixed_bool_float_post_warmup | not_stationary | 0.0 | rejected:StationarityContractError | null | True |
| X92-F2 | full_window_trend_false_positive | stationary | 0.8000000000000056 | not_stationary | 1.6000000000000112 | True |
| X92-C1 | full_window_trend_positive_control | stationary | 0.3999999999999923 | stationary | 0.7999999999999846 | True |

X86 expected reproductions: **5/5** across **2** defect classes.
X92 contract holds: **5/5**.
X92 invalid-call rejections: **18/18**; false accepts: **0**.

## Archived benchmark cross-check

- X86/X92 classification agreements: **4/4**.
- X92/X46 classification agreements: **4/4**.
- X92 stationary: **0**; not stationary: **4**.

## Interpretation and limits

- No flow-solver step, physical C_T accuracy, grid-convergence, or experimental comparison is claimed.
- X92 reuses X86 for unchanged validation, block-count, split-half, and Student-t interval logic; the audit isolates the two new defects rather than reimplementing every protocol item.
- The full-window trend reading follows the frozen protocol wording; if the protocol owner intended the fitted half-window length, the wording and output contract should be clarified explicitly.
- A numeric ndarray already coerced by its caller cannot reveal whether a boolean was present before coercion; X92 closes the mixed Python-sequence path only.
- Same-agent implementation and execution; independent review remains pending.

Disposition: **request_changes_to_x86_before_production_use; x92_pending_independent_review**.
