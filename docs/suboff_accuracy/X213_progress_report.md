# DONE — X213 audits X210: 12/12 residual false accepts, strict gate rejects 12/12

Mission 36879. Reviewed commit `c38f0a256cb2949b30e5392258834ca6d689d701`; target X210 commit `cef72cc386bc1776591226d97ddaa81d1729ceb2`. Disposition: **REQUEST_CHANGES_TO_X210_BEFORE_GENERAL_REUSE**.

## 1. Case introduction

The physical context is the DARPA SUBOFF AFF-1 bare-hull resistance benchmark. The frozen anchor is $L=4.356$ m, $Re_L=1.1647\times10^7$, and $C_{T,exp}=0.003142$. This mission does not compute a new resistance coefficient; it audits the statistical-stationarity evidence gate that protects any future $C_T$ result from malformed force histories and timing metadata.

| Parameter | Value |
|---|---:|
| Synthetic series length | 3000 |
| Warm-up steps | 600 |
| Sample steps | 2400 |
| Sample fraction | 0.800 |
| Flow-through time | 100.0 s |
| Time step | 0.5 s |
| Steps per flow-through | 200 |
| Nominal complete FTT blocks | 12 |
| Base C_T level | 0.003142 |

## 2. Method

A preregistered adversarial campaign applied twelve single-concept residual mutations to an independently constructed 3000-step positive control. X210 was replayed unchanged; X213 added fail-closed checks for unmasked real floating dtype, strictly positive finite C_T, finite $flow\_through/time\_step \ge 1$, finite derived flow-through, pinned dependency hashes, and self-inclusive source identity. Six X201 canonical fixtures and five legal stricter controls were retained as regression controls. A temporary-copy source-drift probe tested whether X210 binds its own tool hash.

## 3. Results

| Metric | Result |
|---|---:|
| X210 residual false accepts | 12/12 |
| X213 strict rejections | 12/12 |
| Canonical decision mismatches | 0/6 |
| Legal stricter controls accepted | 5/5 |
| X210 --check rc after self-drift | 0 |
| X213 self-drift rejected | True |

| Mutation | X210 stationary | X210 flow-through | X213 |
|---|---:|---:|---|
| `bool_series` | True | 15.0 | raised:ValueError |
| `complex_series` | True | 15.0 | raised:ValueError |
| `string_series` | True | 15.0 | raised:ValueError |
| `zero_series` | True | 15.0 | raised:ValueError |
| `negative_series` | True | 15.0 | raised:ValueError |
| `masked_series` | True | 15.0 | raised:ValueError |
| `object_series` | True | 15.0 | raised:ValueError |
| `datetime_series` | True | 15.0 | raised:ValueError |
| `negative_zero_series` | True | 15.0 | raised:ValueError |
| `substep_ftt` | True | 15000.0 | raised:ValueError |
| `overflow_ftt` | True | Infinity | raised:ValueError |
| `overflow_dt` | True | Infinity | raised:ValueError |

| Canonical case | X06 | X210 | X213 | X53 |
|---|---:|---:|---:|---:|
| `zero_ftt_blocks_equal_block_fallback` | True | False | False | False |
| `sample_window_below_20pct` | True | False | False | False |
| `nonunit_dt_ftt_block_aliasing` | True | False | False | False |
| `stationary_positive_control` | True | True | True | True |
| `nonstationary_ramp` | False | False | False | False |
| `nonstationary_oscillation` | False | False | False | False |

## 4. Figure

The figure compares old-gate false accepts, new-gate rejections, canonical mismatches, and legal-control regressions. No field cloud or physical comparison curve is provided because this audit executed **0 solver steps** and produced no velocity, pressure, or force field; a solver plot would be fabricated. The embedded figure is direct gate-audit evidence instead.

## 5. Caveats and limitations

- Same executor family as the target; independent-model review remains pending.
- X53 is an in-repository reference, not an external standard.
- The six-case regression reuses X201 fixtures; the twelve residual mutations use an independently constructed base series.
- No remote/GPU job, no full-repository suite, and no physical $C_T$ computation were performed.
- The X210 self-drift result was reproduced only in a temporary copy; the repository target was not modified.

## 6. Error judgment

No experimental or analytical $C_T$ comparison is made, so the question **“是否 <3%”** is **未评估（不适用）**. The quantitative acceptance evidence is 12/12 residual rejections, 0/6 canonical mismatches, and 5/5 legal controls retained; these are gate-correctness results, not physical-accuracy results. No engineering-acceptance claim is made.

## Verification record

- X213 pytest: 62 passed; combined X213+X210+X201 pytest: 129 passed, 0 failed, 0 skipped.
- X213 `--check` rc=0; X210 `--check` rc=0; strict site scans returned `[]`.
- Wall time since claim at verification: 320.445 s; remote jobs: 0; node-hours: 0.
- Completion level: 已实测 for the container gate campaign; 待独立复核.
