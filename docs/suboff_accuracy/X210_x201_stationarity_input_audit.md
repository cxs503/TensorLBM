# X210 — adversarial audit of the X201 stationarity input contract

- Reviewed target commit: `4f6dbe182a7e351b08e6fb0df8f4636be3942a0c`
- Preregistration: `2026-12-30T16:28:44.659299+00:00`
- Scope: deterministic container-only replay; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; X53 is an in-repository reference, not an external standard.

## Result

X201 falsely accepted **12/12** predeclared malformed-input mutations. X210 rejected **12/12**. The six X201 regression decisions had **0** mismatches against X210 and X53.

## Severity-ranked findings

### F1 — HIGH: X201 trusts inconsistent series length and total-step metadata

- Evidence: Eight predeclared metadata mutations returned stationary=True in X201.
- Affected scope: Any archived force history whose derived step metadata is not bound to the raw series length.
- Remediation: Require len(ct_series) == total_steps and strict integer/domain checks before assessing stationarity.

### F2 — HIGH: X201 accepts negative dt and flow-through time

- Evidence: negative_dt and negative_flow_through_time returned stationary=True with negative flow_through.
- Affected scope: Malformed timing metadata can invert the flow-through account and create one-step CI blocks.
- Remediation: Require finite positive dt and flow_through_time.

### F3 — HIGH: X201 exposes protocol controls that can disable the frozen gates

- Evidence: min_blocks=0 and min_window_fraction=0 returned stationary=True.
- Affected scope: Callers can relax the >=8-block and >=20%-window preconditions without changing source code.
- Remediation: Reject min_blocks<8 and min_window_fraction outside [0.20, 1.0]; reject relaxed statistical thresholds.

## Mutation evidence

| Mutation | X201 | X210 |
|---|---|---|
| `length_short_total_steps_unchanged` | stationary=True | rejected:ValueError |
| `length_long_total_steps_unchanged` | stationary=True | rejected:ValueError |
| `total_steps_bool` | stationary=True | rejected:ValueError |
| `total_steps_float` | stationary=True | rejected:ValueError |
| `total_steps_zero` | stationary=True | rejected:ValueError |
| `total_steps_smaller_than_warmup` | stationary=True | rejected:ValueError |
| `total_steps_larger_than_series` | stationary=True | rejected:ValueError |
| `warmup_not_less_than_total_steps` | stationary=True | rejected:ValueError |
| `negative_dt` | stationary=True | rejected:ValueError |
| `negative_flow_through_time` | stationary=True | rejected:ValueError |
| `zero_min_blocks` | stationary=True | rejected:ValueError |
| `zero_min_window_fraction` | stationary=True | rejected:ValueError |

## Canonical regression

| Case | X06 | X201 | X210 | X53 |
|---|---:|---:|---:|---:|
| `zero_ftt_blocks_equal_block_fallback` | True | False | False | False |
| `sample_window_below_20pct` | True | False | False | False |
| `nonunit_dt_ftt_block_aliasing` | True | False | False | False |
| `stationary_positive_control` | True | True | True | True |
| `nonstationary_ramp` | False | False | False | False |
| `nonstationary_oscillation` | False | False | False | False |

## Checks not run

- No solver step or physical C_T computation.
- No remote or GPU job.
- No full-repository test suite.
- No different-model independent review.
- No concurrency, persistence, permission, retry, or rollback behavior; this is a pure numerical gate.

## Disposition

**REQUEST_CHANGES_TO_X201_BEFORE_GENERAL_REUSE**. The X210 wrapper is a repair proposal only; no existing file or test assertion was modified.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
