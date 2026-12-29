# X53 — fail-closed stationarity gate and X06 adversarial audit

## Scope and method

This audit replays six deterministic synthetic series through the older X06 gate and an independent protocol implementation, then cross-checks four archived benchmark series against X46. No solver steps or remote jobs are used.

The independent gate uses lattice-step flow-through times, requires the 20% sampling-window precondition, and never substitutes equal-duration blocks when fewer than eight complete flow-through blocks exist.

## Synthetic results

| case | expected | X06 | X53 | X06 CI95 % | X53 FTT blocks | X53 CI95 % |
|---|---:|---:|---:|---:|---:|---:|
| zero_ftt_blocks_equal_block_fallback | False | True | False | 0.003 | 0 | null |
| sample_window_below_20pct | False | True | False | 0.0015 | 1 | null |
| nonunit_dt_ftt_block_aliasing | False | True | False | 0 | 16 | 2.75111 |
| stationary_positive_control | True | True | True | 0.0013 | 18 | 0.00129287 |
| nonstationary_ramp | False | False | False | 17.7069 | 18 | 17.7084 |
| nonstationary_oscillation | False | False | False | 1.8131 | 18 | 1.81328 |

X06 misclassifications: **3**; X53 misclassifications: **0**.

## Benchmark cross-check

| run | X46 stationary | X53 stationary | max numeric relative difference |
|---|---:|---:|---:|
| S0-A1-G0 | False | False | 0.000e+00 |
| S0-A1 | False | False | 0.000e+00 |
| S0-A3 | False | False | 0.000e+00 |
| S0-A5 | False | False | 0.000e+00 |

Benchmark agreement: **4/4**; maximum numeric relative difference: **0.000e+00**.

## Interpretation and limits

The three preregistered X06 counterexamples are fail-open: a missing flow-through interval, an undersized sampling window, and a non-unit time step can each produce `stationary=true` without satisfying the frozen protocol. The independent gate rejects all three while retaining the positive control.

The benchmark cross-check validates implementation agreement on archived series; it does not create new physical-accuracy evidence. All four archived series remain未定常 under the protocol. Independent review is pending.
