# Acceptance addendum — predeclared gate remains failed

## Contract versus result
The predeclared contract required every parameter to satisfy relative error `<=1e-5` at both `h=1e-4` and `h=3e-5`.  The threshold was not changed after seeing results.

| FD relative step | max parameter relative error | contract `<=1e-5` | source |
|---:|---:|:---:|---|
| `1e-4` | 1.65612870931e-05 | FAIL | `results.json` |
| `3e-5` | 7.43582322129e-07 | PASS | `results.json` |
| `1e-5` (diagnostic, not in original contract) | 5.9936115508e-08 | PASS | `diagnostic_h1e-5.json` |

The only original-contract failure is `nose_len_mult` at `h=1e-4`: 1.65612870931e-05.  At the diagnostic `h=1e-5`, the same parameter is 1.08679203764e-08.

## Interpretation
The error decreases by roughly two orders of magnitude when the step is reduced from `1e-4` to `1e-5`, while the GEMM/eager gradient difference remains 4.69938734405e-14 and the repeated AD baseline is bitwise identical.  This is consistent with centered-FD truncation error rather than an AD/eager discrepancy.  It does **not** retroactively satisfy the original `h=1e-4` gate.

## Disposition
- Original acceptance: **HONEST-FAIL**.
- Full-geometry adapter and regression tests: implemented and tested; 36/36 task tests and 8/8 existing SUBOFF AD tests pass locally.
- Diagnostic `h=1e-5`: all seven parameters pass `<=1e-5`; `--check` returns 0.
- Engineering usability: **pending independent review**; no experimental C_T accuracy claim is made.
- Recommended follow-up: predeclare an `h -> 0` or Richardson protocol before execution; do not relax a fixed-step gate after observing its result.

## Remote resource ledger
| run | cores | waited s | wall s | wrapper rc | probe/test result |
|---|---:|---:|---:|---:|---|
| full predeclared probe | 1 | 633.7 | 722.6 | 137 | probe rc 1; 562.497 s; original gate failed |
| `h=1e-5` diagnostic | 1 | 392.3 | 482.6 | 0 | probe rc 0; 349.823 s; diagnostic passed |
| first test run | 1 | 61.0 | 147.8 | 1 | 33 passed, 2 failed |
| corrected test run | 1 | 91.3 | 231.6 | 1 | 35 passed, 1 failed |
| final local task tests | 1 | 0 | 7.82 | 0 | 36 passed |
| final local existing AD tests | 1 | 0 | 52.70 | 0 | 8 passed |

The full predeclared probe wrote all artifacts and `rc=1`; its wrapper was terminated at the 600 s wall limit after the 562.497 s probe had already emitted the failed acceptance result.  The returned `probe.rc` is therefore the probe exit code, while the wrapper rc is reported separately.
