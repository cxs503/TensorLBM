# Distributed AD launcher fail-closed audit

## Scope

The audit exercises real child processes and real rank JSON files. It covers stale-output
reuse after non-zero exit, stale-output reuse after timeout, a complete-looking stale result,
and the zero-world boundary. A two-rank FP64 rollout checks that the fix preserves AD gradients.

## Pre-fix reproduction and fixed behavior

| case | pre-fix raised | pre-fix returned stale | fixed raised | disposition |
|---|---:|---:|---:|---|
| nonzero_single_stale | false | true | true | PASS |
| nonzero_complete_stale | false | true | true | PASS |
| timeout_stale | false | true | true | PASS |
| zero_world | true | false | true | PASS |
| cli_summary_stale | true | true | true | PASS |

## Numerical regression

Two-rank FP64, L=12.0, 2 steps; tolerance 1e-12.

| quantity | reference | distributed | relative error |
|---|---:|---:|---:|
| loss | 34.204666929163849 | 34.204666929163871 | 6.232e-16 |
| max per-step force | — | — | 1.263e-15 |
| max shape gradient | — | — | 1.606e-15 |

Per-parameter relative gradient errors:

| parameter | relative error |
|---|---:|
| r_over_l | 1.606e-15 |
| sail_scale | 0.000e+00 |
| fin_scale | 0.000e+00 |
| l_over_d_mult | 1.979e-16 |
| nose_len_mult | 0.000e+00 |
| stern_len_mult | 3.471e-16 |
| sail_x_mult | 0.000e+00 |

## Checks

- Pre-fix source: `eae700224` (86d63dfc63c5).
- Fixed source: `71cf05ab4195` (bec584a7cdbe).
- Failure probes: 3/3 reproduced and closed.
- Stale CLI summary removed on failure: PASS.
- Numerical regression: PASS.

## Limitations

Only single-host loopback transport is exercised. Multi-node transport, concurrent launches
sharing one output directory, and scheduler-specific failure handling are not covered. No
physical field is computed, so no field map or physical convergence curve is applicable.
