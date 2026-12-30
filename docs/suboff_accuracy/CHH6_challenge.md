# CH-H6-r2 — independent challenge of the H6 lane

**Anchor:** `LBM-SUBOFF-BENCH`
**Challenged lane:** `H6`
**Evidence commit:** `671729757d039537d0530c09238e0dc1efb082c2`
**Disposition:** request changes. Retain the qualitative finding that the four archived runs are non-stationary; withdraw the protocol CI95 numbers, the undefined swing multipliers, and the five-flow-through prediction.
**Independent verification:** pending separate review.

## 1. Case introduction

The challenged evidence concerns the SUBOFF AFF-1 bare-hull resistance benchmark. This review does not re-run the solver and does not re-adjudicate physical C_T accuracy. It audits whether four archived 1200-step scalar force histories support H6's statistical conclusions.

| Quantity | Value | Source / status |
| --- | --- | --- |
| Nominal block coefficient Cb | 0.800 | case transcription; not re-adjudicated |
| LPP | 4.261 m | case transcription; not re-adjudicated |
| Maximum diameter | 0.508 m | case transcription; not re-adjudicated |
| Wetted surface area | 5.998 m² | case transcription; not re-adjudicated |
| Archived runs | S0-A1, S0-A1-G0, S0-A3, S0-A5 | raw per-step `ct_cv` histories |
| Primary accuracy gate | 5.0% | frozen case threshold |

| Run | Shape (z,y,x) | Cells | Domain FTT steps | Total domain FTT | H6 hull FTT | ct_cv min | ct_cv max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S0-A1 | [40, 40, 80] | 128000 | 1333.333 | 0.900 | 1.800 | -6.318688 | 6.186101 |
| S0-A1-G0 | [30, 30, 60] | 54000 | 1000.000 | 1.200 | 2.400 | -8.603830 | 8.629969 |
| S0-A3 | [40, 40, 80] | 128000 | 1333.333 | 0.900 | 1.800 | -1.662868 | 1.597070 |
| S0-A5 | [40, 40, 80] | 128000 | 1333.333 | 0.900 | 1.800 | -3.180938 | 3.017403 |

The domain-length flow-through time is twice H6's hull-length value for G1 and 2.4/1.2 = 2 times larger for G0. The archived G1 runs therefore contain 0.9 domain flow-throughs, not 1.8; G0 contains 1.2, not 2.4.

## 2. Method

The recomputation is clean-room: `tools/suboff_accuracy/chh6_recompute.py` does not import `h6_*`. It reads the archived raw series, independently replays H6's arithmetic, and separately implements frozen protocol §4:

1. Domain-length flow-through time `L_domain / U_lattice`.
2. At least two warmup flow-throughs and a sample window of at least 20% of the record.
3. Two-half mean difference ≤2%, with no trend whose fitted change over the full sample window exceeds 1%.
4. At least eight complete post-warmup flow-through blocks; Student-t 95% interval ≤1% of mean C_T.
5. Fail closed: unavailable CI95 or fewer than eight blocks means `未定常`; no finite interval is invented.

The tool also checks area by two quadratures, cell counts, throughput conversion, and an error-budget helper. Long-run archived controls at a different Reynolds number provide a positive control and a partial-run counterexample.

## 3. Recomputed results

### 3.1 Protocol §4 adjudication

| Run | Warmup pass | Minimum warmup feasible | Complete blocks | CI95 half-width | CI95 full width | Half difference | Trend | Stationary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S0-A1 | no | no | 0 | n/a | n/a | 30.902576% | 30.106811% | no |
| S0-A1-G0 | no | no | 1 | n/a | n/a | 31.998087% | 99.259843% | no |
| S0-A3 | no | no | 0 | n/a | n/a | 32.710185% | 104.315913% | no |
| S0-A5 | no | no | 0 | n/a | n/a | 48.350573% | 201.524015% | no |

All four are non-stationary, but not for the reason stated by H6: none has a protocol-valid CI95. The minimum two-flow-through warmup alone exceeds the entire 1200-step record in every case.

### 3.2 H6 arithmetic replay

| Run | H6 best key | Claimed CI95 | Replayed CI95 | Relative difference | Replayed half difference | Replayed trend |
| --- | --- | --- | --- | --- | --- | --- |
| S0-A1 | ftt1_w40 | 30.51% | 30.509922% | 0.000000000000% | 48.287021% | -48.744370% |
| S0-A1-G0 | ftt2_w40 | 46.64% | 46.644033% | 0.000000000000% | 53.669515% | 191.128692% |
| S0-A3 | ftt1_w40 | 61.80% | 61.795788% | 0.000000000000% | 83.448783% | -2.729726% |
| S0-A5 | ftt1_w40 | 143.47% | 143.471616% | 0.000000000000% | 105.098323% | -211.244451% |

The H6 numbers replay to numerical precision. That confirms the implementation arithmetic, not protocol compliance. H6 uses hull-length FTT, no warmup gate, 10% windows, arbitrary equal blocks with discarded remainders, a second-half trend length, and a finite CI even when complete flow-through blocks are absent.

### 3.3 Oscillation multiplier challenge

| Run | Claimed swing | Full range / 0.2 | Max |ct| / first-50 mean | Legacy block max/min |mean| | Metrics within 5% of claim |
| --- | --- | --- | --- | --- | --- |
| S0-A1 | 19.00 | 62.523943 | 19.270244 | 6.829737 | max_abs_over_first_50_mean |
| S0-A1-G0 | 87.00 | 86.168994 | 72.081556 | 87.070133 | full_range_over_0p2, legacy_best_block_max_abs_over_min_abs |
| S0-A3 | 16.00 | 16.299692 | 5.071338 | 22.946101 | full_range_over_0p2 |
| S0-A5 | 30.00 | 30.991701 | 9.701086 | 72.538978 | full_range_over_0p2 |

No single metric reproduces the quartet. The 19× value matches a first-50 normalization for S0-A1; 87× matches a legacy block-extrema ratio for S0-A1-G0; 16× and 30× match full-range/0.2 for S0-A3 and S0-A5. The largest relative error across the four runs is at least 68.30% for every single metric tested.

### 3.4 Long-run controls and repository counterexample

| Control | Re | Total FTT | Actual sampled FTT | Blocks | CI95 half-width | Half difference | Trend | Stationary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sah5r2_re1e3_L060_bfl.json | 1000 | 10.007 | 8.012 | 8 | 0.000501% | 0.000156% | 0.000264% | yes |
| sah5r2_re1e3_L090_stair.json | 1000 | 10.009 | 8.010 | 8 | 0.000580% | 0.000434% | 0.000554% | yes |
| sah5r2_re1e3_L120_stair.json | 1000 | 10.007 | 8.009 | 8 | 0.000355% | 0.000202% | 0.000625% | yes |
| sah5r2_re1e3_L120_stair_partial_invalid.json | 1000 | 7.064 | 5.065 | 5 | 0.000673% | 0.000739% | 0.000703% | no |

The three complete controls independently reproduce CI95 half-widths below 0.001% at about ten total flow-throughs. The partial control has about five sampled flow-throughs and CI95 below 1%, yet only five complete blocks and is correctly non-stationary. This is a direct in-repository counterexample to treating five flow-throughs or CI95 alone as sufficient.

## 4. Claim adjudication

| ID | Verdict | Headline | Confirmed component | Refuted / unverified component |
| --- | --- | --- | --- | --- |
| H6-C1 | **REFUTED** | Four archived 1200-step runs are non-stationary and have CI95 values 46.64% / 30.51% / 61.80% / 143.47%. | All four are non-stationary under the frozen protocol. | The four quoted numbers are not protocol CI95 values; protocol CI95 is unavailable for every run. |
| H6-C2 | **REFUTED** | The ct_cv oscillation swings are 19x / 87x / 16x / 30x. | The archived series have very large oscillations. | No single operational definition reproduces the quartet; each quoted value matches a different normalization/window metric. |
| H6-C3 | **UNVERIFIABLE** | At >=5 flow-through times CI95 will shrink below 1%. | None at the claimed five-flow-through threshold. | Five total flow-throughs cannot satisfy the frozen protocol; five post-warmup flow-throughs still provide fewer than eight blocks. |
| H6-C4 | **REFUTED** | The H6 stationarity implementation follows frozen protocol section 4. | H6 does compute a two-half diagnostic and a block-based interval. | H6 uses hull-length FTT, no warmup gate, sub-20% windows, arbitrary equal blocks, a second-half trend length, and a fail-open finite CI. |
| H6-C5 | **UNVERIFIABLE** | The existing C_T reports are essentially noise-dominated and their uncertainty is nearly 100% statistical. | The archived series are highly oscillatory and fail every stationarity gate. | The cause and fractional error budget cannot be inferred from four non-protocol windows; numerical instability is not excluded. |

## 5. Adversarial findings, severity ranked

| Severity | Finding | Evidence | Required remediation |
| --- | --- | --- | --- |
| High | Quoted CI95 values are not protocol CI95 values. | Protocol table: 0/4 CI95 available; H6 replay uses arbitrary blocks and no warmup. | Withdraw the four numbers as convergence evidence; report `未定常` with unavailable CI95. |
| High | Flow-through time uses hull length rather than domain length. | G1 domain/hull FTT-step ratio = 2; G0 ratio = 2. | Use domain-length FTT in every statistic and ledger field. |
| High | Swing multipliers have no single operational definition. | Each claimed value matches a different metric; every single metric has >5% maximum error. | Define the metric and window before reporting a multiplier. |
| High | Five-flow-through prediction is not a protocol sufficiency condition. | Partial control: ~5 sampled FTT, CI95 <1%, 5 blocks, non-stationary. | Require 2 warmup + 8 complete post-warmup blocks; treat 5 FTT only as a diagnostic ladder point. |
| Medium | Causal claim that uncertainty is nearly 100% statistical is unsupported. | Four short oscillatory records cannot separate sampling from numerical instability. | Run same-configuration long controls and numerical-stability diagnostics. |
| Medium | H6 report and code disagree on the half-window threshold. | Report mentions 10%; frozen protocol and code use 2%. | Use one frozen threshold everywhere. |
| Low | CI half-width versus full-width convention is ambiguous. | H6 reports full width; long-run controls report half-width. | Report both and predeclare the gated convention. |

## 6. Refutation attempts

| ID | Test | Result |
| --- | --- | --- |
| CH-1 | Normalization sensitivity | Half-difference and CI half/full-width normalizations change the numbers but not the non-stationary verdict; protocol CI remains unavailable. |
| CH-2 | Relax CI95 gate from 1% to 5% and 10% | No archived run is rescued; all legacy best-window full widths exceed 10%, and protocol CI is unavailable regardless of gate. |
| CH-3 | Window sensitivity | Every H6 10%/20%/40% tail window is non-stationary; protocol warmup and complete-block preconditions fail independently of window choice. |
| CH-4 | Repository counterexample configuration | A partial long-run control has about five sampled flow-throughs and CI95 below 1%, but only five complete blocks and is correctly non-stationary. |

## 7. Inputs for SP1

### 7.1 Error-budget table

| Evidence grade | Item | Status |
| --- | --- | --- |
| A | No same-configuration AFF-1 protocol-valid statistical error budget is available. | not available |
| B | At Re=1e3 and about ten total flow-throughs, three archived long-run controls independently reproduce CI95 half-widths below 0.001% and pass all three stationarity checks. | container_recomputed |
| B | A partial control with about five sampled flow-throughs has CI95 below 1% but fails the eight-block requirement; five flow-throughs or CI95 alone are insufficient. | container_recomputed |
| C | The four H6 legacy CI95 values replay exactly, but only as non-protocol arbitrary-block full widths; they may be used as diagnostics, not as an admissible error budget. | container_recomputed |

### 7.2 Required distinguishing experiments

1. Same AFF-1 Re=1.1647e7 configuration: at least ten total domain-length flow-throughs, with two warmup and eight complete post-warmup blocks, retaining raw per-step total-force C_T.
2. Fixed-configuration flow-through ladder at five, seven, and ten total flow-throughs to measure CI shrinkage while explicitly marking five/seven as protocol-ineligible.
3. Post-warmup window ladder at 20%, 40%, 60%, and 100% to test window sensitivity without changing the run.
4. Report both CI95 half-width and full width, and both max-absolute and symmetric half-difference normalization.
5. Numerical-stability control tracking sign changes, extrema, finite values, and periodicity to separate sampling uncertainty from solver instability.

## 8. Reproduction

```bash
python3 tools/suboff_accuracy/chh6_recompute.py --repo-root . --output docs/suboff_accuracy/CHH6_claims.json
python3 -m pytest -q tools/suboff_accuracy/chh6_test_recompute.py
python3 tools/suboff_accuracy/chh6_make_report.py --claims docs/suboff_accuracy/CHH6_claims.json --output docs/suboff_accuracy/CHH6_challenge.md
```

## 9. Execution account

| Field | Value |
| --- | --- |
| Started (first commit) | 2026-12-30T20:32:17+00:00 |
| Finished | 2026-12-30T20:42:15.274558+00:00 |
| Wall time | 0h 9m 58s |
| Agent tool calls | not instrumented; work was performed in batched inspection, recomputation, test, and reporting phases |
| Remote jobs | 0 |
| Targeted tests | 32 passed, 1 pre-existing pytest deprecation warning |
| Test exit code | 0 |
| Site gate | all six delivered text/JSON files scanned; every result was [] |
| Final git status | clean |

## 10. Limitations and checks not run

- No remote solver job was submitted.
- No same-configuration AFF-1 long run was available.
- No independent reproduction of the challenged lane's failed remote submissions was attempted.
- No physical C_T accuracy comparison was performed; this challenge audits statistical evidence only.
- The challenged lane's remote submission failure was not independently reproduced.
- No new field cloud or comparison curve was produced: this is a scalar statistical audit of archived evidence, and the task restricts evidence to text/JSON.
- Geometry Cb/L/B values are quoted from the frozen case and were not re-adjudicated in this challenge.

## 11. Error judgment

- **H6 numeric replay error <3%:** yes. The four replayed CI95 values agree with H6 to numerical precision.
- **Protocol CI95 available:** no. The correct protocol result is `未定常` with CI95 unavailable for all four runs.
- **Physical C_T error <3%:** not evaluated. No same-configuration protocol-valid C_T exists in the challenged evidence, and this task did not run the solver.
- **Five-flow-through CI95 <1% prediction:** unverified; the repository partial control shows CI95 <1% is insufficient without eight complete blocks.

## 12. Independence limitations and disposition

This review is independent of the H6 implementation but not independent of the archived raw data. It is container-only, uses no remote solver time, and cannot determine whether the large oscillations arise from sampling, numerical instability, or both. The disposition is **request changes**: keep the qualitative non-stationary conclusion, replace the invalid statistical evidence with protocol-fail-closed reporting, and predeclare the same-configuration experiments listed for SP1.
