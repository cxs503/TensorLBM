# X54 — adversarial audit of the X53 stationarity gate

## Scope and method

This audit replays deterministic synthetic series against X53 and an independent strict reference. The strict reference counts complete flow-through blocks with the exact floating-point duration and uses a Student-t 97.5% quantile computed from a regularized incomplete beta function. No solver step or physical C_T is produced.

Target source SHA-256: `14e47e063e0a31e26fda9f8fcd8f5e5cff53f9cc68d96f84fc1027e162af8e6f`.

## Results

| case | expected | X53 | strict | X53 blocks | strict complete blocks | X53 CI95 % | strict CI95 % | strict t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fractional_ftt_false_positive | False | True | False | 8 | 7 | 1.2338041e-14 | null | null |
| large_dof_normal_approx_false_positive | False | True | False | 32 | 32 | 0.98 | 1.01975672 | 2.03951345 |
| integer_ftt_positive_control | True | True | True | 20 | 20 | 0 | 0 | 2.09302405 |
| seven_blocks_boundary | False | False | False | 7 | 7 | null | null | null |
| eight_blocks_boundary | True | True | True | 8 | 8 | 1.2338041e-14 | 1.23360807e-14 | 2.36462425 |
| warmup_below_2ftt | False | False | False | 10 | 10 | 0 | 0 | 2.26215716 |
| window_below_20pct | False | False | False | 9 | 9 | 1.1253261e-14 | 1.12532812e-14 | 2.30600414 |
| window_exact_20pct | True | True | True | 10 | 10 | 0 | 0 | 2.26215716 |
| half_window_drift | False | False | False | 28 | 28 | 0.789815168 | 0.789749934 | 2.05183052 |
| second_half_trend | False | False | False | 28 | 28 | 0.314607588 | 0.314581603 | 2.05183052 |
| integer_ftt_ci_failure | False | False | False | 20 | 20 | 1.92066852 | 1.9206906 | 2.09302405 |
| fractional_ftt_positive_control | True | True | True | 27 | 26 | 1.6696359e-14 | 2.01010624e-14 | 2.05953855 |
| large_dof_positive_control | True | True | True | 32 | 32 | 2.42945754e-14 | 2.52801598e-14 | 2.03951345 |

Strict-reference matches: **13/13**; X53 false positives: **2**.

## Severity-ranked findings

### X54-F1 — high: Fractional flow-through time is truncated and inflates block count

{"case": "fractional_ftt_false_positive", "flow_through_steps": 10.5, "post_warmup_samples": 80, "strict_n_complete_ftt_blocks": 7, "strict_stationary": false, "x53_block_size_steps": 10, "x53_n_ftt_blocks": 8, "x53_stationary": true}

Affected scope: Any caller passing a non-integer lattice-step flow-through time.

Remediation: Use exact flow-through boundaries for the complete-block count, or reject fractional values until a discrete averaging convention is frozen.

### X54-F2 — high: Normal critical value underestimates the large-block Student-t interval

{"case": "large_dof_normal_approx_false_positive", "n_ftt_blocks": 32, "strict_ci95_pct": 1.0197567231982057, "strict_normal_approx_ci95_pct": 0.9800000000000024, "strict_stationary": false, "strict_t_critical_975": 2.0395134463964064, "x53_ci95_pct": 0.9800000000000024, "x53_stationary": true}

Affected scope: Any series with more than 31 FTT blocks and a true CI near the 1% threshold.

Remediation: Use the Student-t 97.5% quantile for every block count; do not switch to 1.96 above 30 dof.

## Checks not run and limitations

- No flow-solver execution, remote compute, or AFF-1 experimental comparison was performed.
- The strict reference shares the protocol text with X53; this is an implementation audit, not an independent statistical standard.
- The result is bound to the target source hash above and must be rerun for other revisions.

## Disposition

**request_changes**. The two reproduced false positives are blocking for reuse of X53 as a general fail-closed protocol gate. Independent review remains pending.
