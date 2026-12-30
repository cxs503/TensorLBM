# X213 — residual adversarial audit of the X210 stationarity input gate

- Reviewed target commit: `cef72cc386bc1776591226d97ddaa81d1729ceb2`
- Preregistration: `2026-12-30T16:59:03.762440+00:00`
- Scope: deterministic container-only replay; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; X53 is an in-repository reference, not an external standard.

## Result

X210 falsely accepted **12/12** predeclared residual mutations. X213 rejected **12/12**. The six canonical cases had **0** mismatches, and **5/5** legal stricter controls remained accepted.

## Severity-ranked findings

### F1 — HIGH: X210 silently coerces non-floating and non-real series to float64

- Evidence: bool, complex, string, object, and datetime series all returned stationary=True; complex input additionally emitted ComplexWarning.
- Affected scope: Any archived force history with ambiguous dtype semantics.
- Remediation: Require an unmasked real floating dtype before conversion; reject bool, complex, object, string, datetime, and timedelta arrays.

### F2 — HIGH: X210 accepts zero, negative, and negative-zero C_T series as stationary

- Evidence: zero_series, negative_series, and negative_zero_series returned stationary=True with CI95=0.0%.
- Affected scope: Malformed resistance histories can satisfy every statistical criterion.
- Remediation: Require every sampled C_T value to be finite and strictly positive before stationarity analysis.

### F3 — HIGH: X210 drops masked-array semantics without rejection

- Evidence: masked_series returned stationary=True because np.asarray discarded the mask.
- Affected scope: Missing or invalid samples can be hidden while the underlying buffer is analyzed.
- Remediation: Reject masked arrays explicitly rather than silently stripping their mask.

### F4 — HIGH: X210 accepts sub-step FTT timing and infinite derived flow-through

- Evidence: substep_ftt produced 2400 one-step blocks; overflow_ftt and overflow_dt returned stationary=True with flow_through=Infinity.
- Affected scope: Invalid timing metadata can alias blocks and invalidate the frozen stationarity account.
- Remediation: Require finite flow_through_time/dt >= 1, finite 2*flow_through_time, and finite derived flow-through before delegation.

### F5 — MEDIUM: X210 evidence does not bind the X210 tool itself

- Evidence: A temporary self-edit that newly accepts 2-D column input left X210 --check at rc=0 and the new input stationary=True.
- Affected scope: Behavior-changing edits outside the existing mutation campaign are not detected by the evidence check.
- Remediation: Include the audit tool and all runtime dependencies in source_sha256; X213 implements this and rejects its own source drift.

## Mutation evidence

| Mutation | X210 | X213 |
|---|---|---|
| `bool_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `complex_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `string_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `zero_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `negative_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `masked_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `object_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `datetime_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `negative_zero_series` | stationary=True; flow_through=15.0 | rejected:ValueError |
| `substep_ftt` | stationary=True; flow_through=15000.0 | rejected:ValueError |
| `overflow_ftt` | stationary=True; flow_through=Infinity | rejected:ValueError |
| `overflow_dt` | stationary=True; flow_through=Infinity | rejected:ValueError |

## Canonical regression

| Case | X06 | X210 | X213 | X53 |
|---|---:|---:|---:|---:|
| `zero_ftt_blocks_equal_block_fallback` | True | False | False | False |
| `sample_window_below_20pct` | True | False | False | False |
| `nonunit_dt_ftt_block_aliasing` | True | False | False | False |
| `stationary_positive_control` | True | True | True | True |
| `nonstationary_ramp` | False | False | False | False |
| `nonstationary_oscillation` | False | False | False | False |

## Source integrity

- X210 report binds its own tool: `False`.
- X210 `--check` rc after temporary self-drift: `0`.
- New 2-D input stationary after X210 self-drift: `True`.
- X213 report binds its own tool: `True`.
- X213 self-hash changed under drift: `True`.
- X213 evidence rejects self-drift: `True`.

## Checks not run

- No solver step or physical C_T computation.
- No remote or GPU job.
- No full-repository test suite.
- No different-model independent review.
- No concurrency, persistence, permission, retry, or rollback behavior; this is a pure numerical gate.

## Disposition

**REQUEST_CHANGES_TO_X210_BEFORE_GENERAL_REUSE**. The X213 wrapper is a repair proposal only; no existing file or test assertion was modified.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
