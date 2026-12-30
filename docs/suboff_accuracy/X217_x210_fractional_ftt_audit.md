# X217 — adversarial audit of X210 fractional-FTT partitioning

- Reviewed target commit: `cef72cc386bc1776591226d97ddaa81d1729ceb2`
- Preregistration: `2026-12-30T17:12:33.532463+00:00`
- Scope: deterministic local numerical audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; X59 is an in-repository reference.

## Result

X210 disagreed with X59 on **12/12** predeclared fractional-FTT cases: **7** false accepts and **5** false rejects. X217 matched X59 verdict and block count on **12/12** cases and had **0** mismatches on **6** integer-FTT legal controls.

## Method

Each case uses a constant positive C_T series, so split-half drift and trend are zero and the verdict isolates CI95 block counting. X210 uses `round(flow_through_time/dt)`; X59 and X217 use untruncated discrete FTT boundaries. The twelve cases were registered before execution.

## Severity-ranked findings

### F1 — HIGH: X210 rounds fractional steps-per-FTT and falsely accepts incomplete block counts

- Evidence: 7/12 predeclared round-down cases returned stationary=True in X210 while X59 reported fewer than eight complete FTT blocks.
- Affected scope: Any fractional-FTT force history can enter SP1 without the frozen eight-block CI95 precondition.
- Remediation: Count and partition complete blocks with untruncated FTT boundaries; never round the block duration.

### F2 — MEDIUM: X210 rounding up fractional steps-per-FTT falsely rejects valid histories

- Evidence: 5/12 predeclared round-up cases returned stationary=False in X210 while X59 found at least eight complete FTT blocks.
- Affected scope: Valid stationary evidence can be discarded, increasing confirmation-run cost and biasing evidence selection.
- Remediation: Use exact discrete FTT boundaries for both block count and block means.

### F3 — INFO: The minimal exact-boundary repair preserves integer-FTT controls

- Evidence: X217 matched X59 on 12/12 fractional cases and had 0 mismatches on 6 integer-FTT legal controls.
- Affected scope: Repair is localized to CI95 block partitioning; split-half and trend formulas remain unchanged.
- Remediation: Keep the repair as a new-file proposal pending independent review and integration.

## Fractional-FTT evidence

| Case | FTT steps | post-warmup | X210 blocks/verdict | X59 blocks/verdict | X217 blocks/verdict | X210 error |
|---|---:|---:|---:|---:|---:|---|
| `round_down_10p5_80` | 10.5 | 80 | 8/True | 7/False | 7/False | false_accept |
| `round_down_2p5_16` | 2.5 | 16 | 8/True | 6/False | 6/False | false_accept |
| `round_down_4p5_32` | 4.5 | 32 | 8/True | 7/False | 7/False | false_accept |
| `round_down_6p5_48` | 6.5 | 48 | 8/True | 7/False | 7/False | false_accept |
| `round_down_8p5_64` | 8.5 | 64 | 8/True | 7/False | 7/False | false_accept |
| `round_down_12p5_96` | 12.5 | 96 | 8/True | 7/False | 7/False | false_accept |
| `round_down_14p5_112` | 14.5 | 112 | 8/True | 7/False | 7/False | false_accept |
| `round_up_1p5_15` | 1.5 | 15 | 7/False | 10/True | 10/True | false_reject |
| `round_up_3p5_30` | 3.5 | 30 | 7/False | 8/True | 8/True | false_reject |
| `round_up_5p5_45` | 5.5 | 45 | 7/False | 8/True | 8/True | false_reject |
| `round_up_7p5_60` | 7.5 | 60 | 7/False | 8/True | 8/True | false_reject |
| `round_up_9p5_76` | 9.5 | 76 | 7/False | 8/True | 8/True | false_reject |

## Integer-FTT legal controls

| Control | Expected | X210 | X217 | Match |
|---|---:|---:|---:|---|
| `integer_eight_blocks_constant` | True | True | True | True |
| `integer_seven_blocks_constant` | False | False | False | True |
| `integer_ten_blocks_constant` | True | True | True | True |
| `integer_half_window_drift` | False | False | False | True |
| `integer_second_half_ramp` | False | False | False | True |
| `integer_ci95_failure` | False | False | False | True |

## Checks not run

- No solver step or physical C_T computation.
- No remote or GPU job.
- No full-repository test suite.
- No different-model independent review.
- No filesystem permission, symlink, concurrent-writer, retry, or rollback testing.

## Disposition

**REQUEST_CHANGES_TO_X210_FRACTIONAL_FTT_PARTITIONING_BEFORE_REUSE**. The X217 repair is a proposal only; no existing file or test assertion was modified.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
