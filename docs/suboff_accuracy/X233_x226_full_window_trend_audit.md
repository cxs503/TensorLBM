# X233 — full-window trend audit of X226

- Reviewed target commit: `0726065b7534e91d64a4ca820112fec308e98cb8`
- Preregistration: `2026-12-30T18:51:04.013066+00:00`
- Scope: deterministic local numerical audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same executor; independent review not run.

## Result

X226 falsely accepted **12/12** predeclared histories whose full-window trend exceeds 1%. X233 rejected **12/12**, accepted **10/10** legal controls, and preserved **4/4** prior X226 mutation rejections.

## Method

Each mutation has a constant first half and a symmetric linear ramp in the second half of the post-warm-up window, so the two-half mean difference is zero. The predeclared amplitudes make the X226 half-window trend 0.84%–0.99% while the same fitted slope times the full sampling-window length is 1.68%–1.98%. X233 keeps the X226 exact-ratio, scale, split-half, block-count, and CI95 checks, then independently recomputes the trend with the full post-warm-up sample count.

## Mutation results

| Case | samples | FTT steps | X226 stationary | half trend % | full trend % | X233 stationary |
|---|---:|---:|---|---:|---:|---|
| full_window_trend_n16_a1 | 16 | 2 | True | 0.8400 | 1.6800 | False |
| full_window_trend_n16_a2 | 16 | 2 | True | 0.8800 | 1.7600 | False |
| full_window_trend_n16_a3 | 16 | 2 | True | 0.9200 | 1.8400 | False |
| full_window_trend_n16_a4 | 16 | 2 | True | 0.9600 | 1.9200 | False |
| full_window_trend_n24_a1 | 24 | 3 | True | 0.8400 | 1.6800 | False |
| full_window_trend_n24_a2 | 24 | 3 | True | 0.9000 | 1.8000 | False |
| full_window_trend_n24_a3 | 24 | 3 | True | 0.9600 | 1.9200 | False |
| full_window_trend_n24_a4 | 24 | 3 | True | 0.9900 | 1.9800 | False |
| full_window_trend_n32_a1 | 32 | 4 | True | 0.8400 | 1.6800 | False |
| full_window_trend_n32_a2 | 32 | 4 | True | 0.9000 | 1.8000 | False |
| full_window_trend_n32_a3 | 32 | 4 | True | 0.9600 | 1.9200 | False |
| full_window_trend_n32_a4 | 32 | 4 | True | 0.9900 | 1.9800 | False |

## Legal controls

| Control | X226 stationary | full trend % | X233 stationary |
|---|---|---:|---|
| constant_16 | True | 0.000000 | True |
| constant_24 | True | 0.000000 | True |
| constant_32 | True | 0.000000 | True |
| positive_ramp_16 | True | 0.800000 | True |
| positive_ramp_24 | True | 0.720000 | True |
| positive_ramp_32 | True | 0.800000 | True |
| low_scale_constant_16 | True | 0.000000 | True |
| low_scale_ramp_16 | True | 0.800000 | True |
| float32_ramp_16 | True | 0.800001 | True |
| full_trend_near_boundary_16 | True | 0.999840 | True |

## Severity-ranked finding

### X233-F1 — HIGH: half-window normalization defeats the protocol trend item

X226 fits the slope on the second half of the post-warm-up window but multiplies it by the half-window length. The frozen protocol requires the full sampling window length. The twelve predeclared ramps therefore pass X226 while their full-window trend is almost twice the 1% limit.

- Affected scope: stationarity evidence and SP1 error-budget eligibility.
- Remediation: multiply the second-half fitted slope by the full post-warm-up sample count and fail closed when that value exceeds the frozen limit.
- Reproduction: run `python3 tools/suboff_accuracy/x233_x226_full_window_trend_audit.py --check`.

## Limits and disposition

- Disposition: `REQUEST_CHANGES_TO_X226_TREND_WINDOW_BEFORE_REUSE`.
- No physical C_T accuracy, grid convergence, high-Re run, or experimental comparison was performed.
- `<3%` versus experiment is not evaluated.
- The X233 companion gate is a new-file proposal pending independent review.
