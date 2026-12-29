# X59 - exact fail-closed SUBOFF stationarity gate

## Scope and method

X59 repairs the two X54 findings without modifying existing files. It counts only complete, untruncated flow-through-time blocks, maps fractional boundaries explicitly, and uses the Student-t 97.5% quantile for every block count. The audit replays 13 deterministic synthetic cases and recomputes four archived `ct_cv` series; it runs no solver steps and requests no remote compute.

## Synthetic regression

| case | expected | X53 | X59 | complete FTT blocks | X59 CI95 % | repaired |
|---|---:|---:|---:|---:|---:|---:|
| fractional_ftt_false_positive | False | True | False | 7 | null | True |
| large_dof_normal_approx_false_positive | False | True | False | 32 | 1.0197567232 | True |
| integer_ftt_positive_control | True | True | True | 20 | 0 | False |
| seven_blocks_boundary | False | False | False | 7 | null | False |
| eight_blocks_boundary | True | True | True | 8 | 1.23360807399e-14 | False |
| warmup_below_2ftt | False | False | False | 10 | 0 | False |
| window_below_20pct | False | False | False | 9 | 1.12532812201e-14 | False |
| window_exact_20pct | True | True | True | 10 | 0 | False |
| half_window_drift | False | False | False | 28 | 0.789749934014 | False |
| second_half_trend | False | False | False | 28 | 0.31458160297 | False |
| integer_ftt_ci_failure | False | False | False | 20 | 1.9206905978 | False |
| fractional_ftt_positive_control | True | True | True | 26 | 2.01010624083e-14 | False |
| large_dof_positive_control | True | True | True | 32 | 2.52801597586e-14 | False |

X59 expectation matches: **13/13**.
X53 false positives reproduced: **2**; repaired by X59: **2**.

## Repaired counterexamples

- **X59-F1**: `flow_through_steps=10.5` with 80 post-warm-up samples has exactly **7** complete blocks; X53 truncates to 10 and reports 8. X59 returns `not_stationary`.
- **X59-F2**: the 32-block counterexample has exact Student-t CI95 **1.0197567231982057%**, versus the normal approximation **0.98000000000000242%**. X59 returns `not_stationary`.

## Archived benchmark cross-check

| run | X46 stationary | X59 stationary | complete FTT blocks | classification agrees |
|---|---:|---:|---:|---:|
| S0-A1-G0 | False | False | 0 | True |
| S0-A1 | False | False | 0 | True |
| S0-A3 | False | False | 0 | True |
| S0-A5 | False | False | 0 | True |

Archived classification agreements: **4/4**; stationary: **0**; not stationary: **4**.
Maximum shared numeric relative difference from X46: **0**.

## Interpretation and limits

The two repaired cases are blocking correctness fixes for any general reuse of X53. The four archived series remain未定常 because their post-warm-up windows contain no complete flow-through block. This is an implementation and provenance result only; it does not establish physical C_T accuracy or grid convergence.

## Disposition

**pending independent review**. The corrected gate is fail-closed on the registered corpus and reproduces the archived classifications. The executor does not self-approve.
