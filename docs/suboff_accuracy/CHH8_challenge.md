# [锚点=LBM-SUBOFF-BENCH] suboff-acc CH-H8: cross-model challenge of the H8 lane - independently recompute and try to refute every headline claim, adjudicate CONFIRMED / REFUTED / UNVERIFIABLE (container-only)

## 0. Status and disposition

- Reviewed H8 revision: `c8cb9336a`. The H8 report is not on the current main line; it was read from the reviewed H8 worktree.
- Adjudication: **8 CONFIRMED / 9 REFUTED / 7 UNVERIFIABLE** across 24 claims.
- Disposition: **REQUEST CHANGES** to the H8 report and budget before its numbers are used for confirmation-run planning.
- Completion: P0 source review complete; P1 independent tool, tests and machine-readable claims complete; P2 report and shared-blackboard note complete. Independent review remains pending.
- Remote jobs submitted by this challenge: **0**. Remote node-hours: **0**. All checks were container-only and lightweight.

### Blocking findings

1. The five-flow-through confirmation budget is not protocol-compliant under the frozen rule of at least eight post-warm-up flow-through blocks. The minimum is ten total flow-throughs, doubling the L=240 step budget from 120000 to 240000.
2. The repository already contains a two-node, 16-workers-per-node measurement: 0.38483 s/step and 950.5 MLUPS over 2000 completed steps. It refutes both the literal “unmeasured” premise and the 0.9 s/step inference.
3. The 0.245-0.34 s/step fast-batch range is not supported by a primary same-configuration record. The 0.244847 value is a carried-over reference from a failed probe; the full range also appears in a different-workload report.
4. The reported 14.9% repeat spread mixes the slowest mean with the fastest single step. The mean-to-mean range is 10.3275%.
5. The named 296/592-core jobs never dispatched, so they have no s/step, MLUPS or batch field. “Normal queue” is not independently established and must not be read as usable capacity.
6. The small-K route fails the preregistered mean-improvement criterion at P=4 (0.8435% versus 5%). The latest findings withdraw the speedup claim, but one report sentence still literally claims a shorter confirmation run.

## 1. Case, reference and acceptance criteria

The object is the DARPA SUBOFF bare-hull AFF-1 / S0 case. The frozen case uses L=4.356 m, LPP=4.261 m, Dmax=0.508 m, displacement=0.708 m³, wetted area=5.998 m², nominal Cb=0.8 and recorded L/D=8.57. The primary resistance anchor is Re=1.1647e7 with C_T_exp=0.003142 and a 5% acceptance band; the strict reporting band is 3% and the platform hard gate is 15%.

This challenge does not compute a new C_T and does not re-adjudicate resistance accuracy. It audits the throughput and compute-budget evidence that would be used to plan a later confirmation run. Geometry values above are quoted from `benchmarks/LBM-SUBOFF-BENCH/case.json`; no geometry gate was re-run. Therefore the question “is the C_T error <3%?” is **not applicable** to this deliverable.

## 2. Independent method

1. Reconstructed the production `suboff_fast_cpu.step()` call graph with Python AST, counting direct `torch.mm` calls and calls to `gemm_step._mm` without importing any H8 lane module.
2. Re-read the six raw L=240 SRES records and recomputed step time, MLUPS, repeat spread, setup/launch overhead, budget wall time and two leave-one-out schemes.
3. Re-grouped the shared L=120 ledger rows by run ID and recomputed the on/off means and MLUPS from `cells_total`.
4. Parsed the H8 job and GPU JSON, the H8 report and the latest H8 findings. Queue reasons without raw scheduler output were graded C rather than treated as independently verified.
5. Applied the frozen stationarity protocol directly: warm-up ≥2 flow-throughs, sample window ≥20%, two-half mean difference ≤2%, trend ≤1%, and at least eight flow-through block means with CI95 ≤1%.
6. Ran adversarial re-normalizations, a harsher holdout, a CI-threshold relaxation, a sample-window reinterpretation and a repository counterexample search.

Evidence grades used for SP1: **A** = same-configuration raw comparison or source-confirmed invariant; **B** = cross-configuration, carried-over or confounded inference; **C** = single-source narrative, literature-style citation or non-primary record.

## 3. Recomputed numbers

### 3.1 Code route and queue metadata

| item | original | independent result | relative difference | verdict |
|---|---:|---:|---:|---|
| direct `torch.mm` calls in `step()` | 2 | 2 | 0% | CONFIRMED |
| `gemm_step._mm` calls in `step()` | 0 | 0 | 0% | CONFIRMED |
| exclusive 592-core jobs with a measurement | 0 | 0 | n/a | CONFIRMED |
| non-exclusive 296/592-core jobs dispatched | 0 | 0 | n/a | CONFIRMED metadata |
| scheduler state described as normal | narrative | raw reason unavailable | n/a | UNVERIFIABLE |

| named job | cores | exclusive | waited s | s/step | MLUPS | batch | verdict |
|---|---:|---|---:|---:|---:|---|---|
| sah8_l240_a2 | 296 | no | 1482.5358 | n/a | n/a | n/a | UNVERIFIABLE |
| sah8_l120_3 | 592 | no | 1486.5407 | n/a | n/a | n/a | UNVERIFIABLE |
| sah8_l240_b2 | 592 | no | 1481.2133 | n/a | n/a | n/a | UNVERIFIABLE |

All three are confirmed as shared, non-exclusive requests with no terminal solver result. Their throughput is unverifiable, not zero and not a valid performance point.

### 3.2 L=120 small-K A/B

| configuration | off mean s/step | on mean s/step | on/off | mean improvement | 5% mean gate |
|---|---:|---:|---:|---:|---|
| P8 | 0.503614 | 0.44264 | 0.878926 | 12.107% | PASS |
| P4 | 0.372575 | 0.369433 | 0.991565 | 0.84352% | FAIL |

The arithmetic is confirmed, but the run used a shared secondary CPU and only 40 timed steps. It supports a kernel-effect statement only, not a target-hardware budget. The P=4 mean gate fails; the latest findings correctly say the route is not a confirmation-run lever.

### 3.3 L=240 raw evidence and cross-validation

| quantity | H8 report | independent result | relative difference |
|---|---:|---:|---:|
| mean s/step | 0.6152 | 0.615219 | 0.0031% |
| MLUPS, mean of ratios | 595 | 595.688 | 0.1157% |
| MLUPS, ratio of means | n/a | 594.557 | n/a |
| repeat spread | 14.9% | 10.328% | -30.688% |
| mixed max-mean/min-fastest spread | n/a | 14.88% | n/a |

| holdout | predicted wall s | measured wall s | relative error |
|---|---:|---:|---:|
| bl240_p2a_r_evidence_set_A_r1 | 1274.3074 | 1329.96 | -4.18453% |
| bl240_p2a_r_evidence_set_A_r2 | 1272.6888 | 1338.053 | -4.88502% |
| bl240_p2b_r_evidence_set_B_r1 | 1297.7358 | 1212.818 | 7.00169% |
| bl240_p2b_r_evidence_set_B_r2 | 1298.588 | 1208.557 | 7.44946% |
| bl240_p2c_r_evidence_set_C_r1 | 1288.9796 | 1256.599 | 2.57684% |
| bl240_p2c_r_evidence_set_C_r2 | 1269.1974 | 1355.51 | -6.36754% |

All six report rows reproduce to rounding. The maximum same-length leave-one-run-out error is 7.44946%. Leaving one entire evidence set out raises the maximum to 9.22369%, still below 15%. Neither is an independent-run-length validation.

### 3.4 Budget and protocol minimum

| quantity | H8 five-flow-through budget | independent protocol minimum | ratio |
|---|---:|---:|---:|
| L=240 steps | 120000 | 240000 | 2.0 |
| slow single-node wall h | 20.5261 | 41.0146 | 2.0 |
| slow single-node wall range h | 18.5695..21.621 | 38.9685..43.2043 | 2.0 |
| fast single-node wall range h, H8 premise | 8.17..11.33 | 16.3333..22.6667 | 2.0 |
| measured two-node P=16 wall h | 30.0 inferred | 12.8277 at 120000 steps; 25.6553 at 240000 | >2 |

The H8 five-flow-through multiplication is arithmetically correct. It is not a sufficient confirmation-run budget under the frozen eight-block rule. Even the alternative reading of five sampled flow-throughs plus two warm-up flow-throughs gives seven total, still below ten.

### 3.5 Repository counterexample and fast-reference provenance

| quantity | H8 premise/inference | repository evidence | implication |
|---|---:|---:|---|
| two-node P=16 s/step | 0.9 inferred | 0.38483 measured | inference is 133.87% high |
| two-node P=16 wall h at 120000 steps | 30 | 12.8277 | refuted |
| two-node P=16 node-hours at 120000 steps | 60 | 25.6553 | refuted |
| fast reference JSON | claimed absent | present, but rc=255 and zero completed runs | literal claim refuted; evidence remains grade C |
| 0.245-0.34 same-config range | asserted | no primary same-config record; later same-config measurements are 0.628251 and 0.615219 s/step | not a valid budget input |

### 3.6 GPU short-run points

| point | H8 | independent | verdict |
|---|---:|---:|---|
| depth 2 s/root-step | 0.51379733396 | 0.51379 | CONFIRMED |
| depth 2 MLUPS(root) | 3.80003528814 | 3.800089531 | CONFIRMED |
| depth 2 five-flow-through h | 3.57 | 3.5679861 | CONFIRMED |
| depth 3 upper bound s/root-step | 1.9117260314 | 1.911726031 | CONFIRMED, no valid throughput |

The depth-3 110-step invocation is non-finite at root step 71, so no throughput is reported. The H8 job note that attaches the depth-3 failure to the depth-2 job is a non-blocking attribution defect.

## 4. Claim-by-claim adjudication

| ID | verdict | claim | grade |
|---|---|---|---|
| C1 | CONFIRMED | The production fast path performs two collision products with direct torch.mm and never calls gemm_step._mm. | A |
| C2 | CONFIRMED | Whole-node exclusive requests were unavailable because the scheduler limit was exceeded. | C |
| C3 | UNVERIFIABLE | Non-exclusive 296/592-core requests were in a normal queue. | C |
| C4 | UNVERIFIABLE | Throughput point sah8_l240_a2 has s/step, MLUPS, batch and sharing metadata. | C |
| C5 | UNVERIFIABLE | Throughput point sah8_l120_3 has s/step, MLUPS, batch and sharing metadata. | C |
| C6 | UNVERIFIABLE | Throughput point sah8_l240_b2 has s/step, MLUPS, batch and sharing metadata. | C |
| C7 | CONFIRMED | The L=120 small-K A/B mean step times and on/off ratios are arithmetically reproducible. | B |
| C8 | REFUTED | The small-K route is at least 5% faster in the mean at both P=8 and P=4. | B |
| C9 | CONFIRMED | The six L=240 slow-batch runs have mean 0.6152 s/step and about 595 MLUPS. | A |
| C10 | REFUTED | The repeat-to-repeat spread of mean step times is 14.9%. | A |
| C11 | CONFIRMED | The five-flow-through L=240 budget arithmetic is correct. | A |
| C12 | REFUTED | The L=120 budget rows are labelled as extrapolation from L=None. | A |
| C13 | REFUTED | Five flow-throughs are sufficient for the confirmation-run budget. | A |
| C14 | REFUTED | The 244.8 ms fast-batch reference has no JSON record in the repository. | C |
| C15 | REFUTED | 0.245-0.34 s/step is a same-configuration L=240 P=16 fast-batch range. | C |
| C16 | REFUTED | The two-node, 16-workers-per-node configuration was unmeasured. | B |
| C17 | REFUTED | The two-node P=16 path can be inferred as 0.9 s/step, 30 h and 60 node-hours. | B |
| C18 | CONFIRMED | The checked-in H8 leave-one-out table is reproduced by the raw evidence and current H8 generator. | A |
| C19 | UNVERIFIABLE | The wall-clock model has been validated at an independent run length. | C |
| C20 | UNVERIFIABLE | The wall clock is predictable within +/-15% for the confirmation run. | B |
| C21 | UNVERIFIABLE | Single-node fast-batch P=16 is the cheapest protocol-compliant confirmation path. | C |
| C22 | CONFIRMED | GPU depth 2 has 0.5138 s/root-step, 3.80 MLUPS and 3.57 h for five flow-throughs. | B |
| C23 | CONFIRMED | GPU depth 3 has no valid throughput because the 110-step invocation becomes non-finite at root step 71. | B |
| C24 | REFUTED | The H8 job notes attribute the depth-3 failure to the depth-2 job. | A |

Full original values, recomputed values, relative differences, methods and evidence paths are machine-readable in `docs/suboff_accuracy/CHH8_claims.json`.

## 5. Refutation attempts

- **R1 — MLUPS normalization:** mean of per-run MLUPS versus ratio of mean cells to mean step time. Result: 595.688 versus 594.557 MLUPS; 0.19% difference; conclusion unchanged.
- **R2 — repeat-spread normalization:** mean-to-mean range versus mixed max-mean/min-fastest range. Result: 10.3275% versus 14.8797%; H8 14.9% headline refuted.
- **R3 — stationarity threshold and block count:** apply frozen 1% CI95 and eight flow-through blocks; also test 5% CI95. Result: five total flow-throughs leave only three sampled blocks and fail under both thresholds.
- **R4 — sample-window interpretation:** five sampled flow-throughs plus two warm-up flow-throughs. Result: seven total flow-throughs is 1.4 times the H8 budget but still below the ten-flow-through protocol minimum.
- **R5 — harsher holdout:** leave one entire evidence set out instead of one run out. Result: maximum same-length error rises from 7.449% to 9.224%, still below 15%; independent-length claim remains untested.
- **R6 — repository counterexample:** use the existing two-node P=16 measurement instead of H8's 0.9 s/step inference. Result: 0.38483 s/step and 12.83 h for 120000 steps; inference error 133.9%.
- **R7 — GEMM metric:** compare preregistered mean improvement with fastest-step improvement. Result: mean improvement is 12.11% at P=8 but 0.84% at P=4; fastest-step improvement does not rescue the frozen mean criterion.

## 6. Inputs for SP1

| item | grade | permitted use |
|---|---|---|
| L=240 single-node P=16 slow-batch throughput | A | throughput only; long-run wall extrapolation is grade B until a protocol-compliant run exists |
| L=120 P=4/P=8 small-K A/B | B | kernel effect only; shared secondary CPU and 40 timed steps exclude target-budget use |
| two-node P=16 slow-batch carried-over point | B | counterexample to the unmeasured premise; not a target budget until same-batch non-oversubscribed repetition |
| fast-batch 0.244847 s/step reference | C | do not enter the budget as a primary measurement |
| GPU depth-2 short-run throughput | C | cost indication only; no accuracy equivalence |

### Distinguishing experiments to request

- Same-batch exclusive single-node P=16 fast-versus-slow A/B with raw SRES and at least three repeats.
- Same-batch two-node P=16 run without allocation oversubscription, with overlap off/on and raw rank timings.
- Independent-length wall-model validation: fit on 2000 steps and test on a different fixed length.
- Protocol-compliant C_T run with at least ten total flow-throughs, eight post-warm-up flow-through blocks, and raw time series.
- Interleaved or randomized small-K on/off order on one unchanged allocation to remove monotonic load drift.

## 7. Reproduction

```bash
python3 -m pytest -q tools/suboff_accuracy/chh8_test_recompute.py
python3 tools/suboff_accuracy/chh8_recompute.py \
  --repo . --ledger "$SUBOFF_LEDGER" --h8-root "$H8_ROOT" \
  --output /tmp/chh8_summary.json
python3 tools/suboff_accuracy/chh8_build_claims.py \
  --repo . --ledger "$SUBOFF_LEDGER" --h8-root "$H8_ROOT" \
  --findings "$H8_FINDINGS" --output docs/suboff_accuracy/CHH8_claims.json
python3 tools/suboff_accuracy/chh8_make_report.py \
  --claims docs/suboff_accuracy/CHH8_claims.json \
  --summary /tmp/chh8_summary.json --output docs/suboff_accuracy/CHH8_challenge.md
```

`SUBOFF_LEDGER`, `H8_ROOT` and `H8_FINDINGS` are caller-supplied locations for the shared run record and the reviewed H8 artifacts. No external path is embedded in the repository.

## 8. Wall-clock and tool-call account

| check | count | wall time | result |
|---|---:|---:|---|
| targeted pytest | 1 | 0.17 s | 16 passed |
| independent summary generator | 1 | <1 s | JSON written |
| claims generator | 1 | <1 s | 24 claims written |
| report generator | 1 | <1 s | Markdown written |
| syntax / JSON validation | 2 | <1 s | passed |
| strict content self-check | every added file | <1 s each | `[]` |
| remote solver jobs | 0 | 0 node-hours | not run |

## 9. Error judgment, limitations and checks not run

- No C_T was computed, so no C_T-versus-reference error and no “<3%” accuracy statement is made.
- Reproduced arithmetic is tight: the L=240 budget mean differs from the report by 0.019%, the GPU depth-2 step time by 0.0014%, and all six LOO rows agree to report rounding.
- Material audit discrepancies exceed 3%: repeat spread -30.69%, two-node inference +133.87%, and protocol step budget +100%. These are the refuted claims, not tolerance adjustments.
- Raw scheduler messages and the primary L=120 A/B JSON were not available in the repository; those items remain grade B/C.
- Not run: remote solver execution, C_T accuracy/stationarity, independent run-length validation, full repository test suite, and raw scheduler-log verification.
- No figure is included because this is a container-only evidence audit with no new solver field or accuracy curve; the task explicitly excludes remote runs. Tables and raw JSON references are the appropriate evidence.

## 10. Final disposition

**REQUEST CHANGES.** Keep the confirmed code-routing fact, the raw L=240 throughput, the reproduced LOO arithmetic and the GPU short-run readings. Correct the repeat-spread statistic, the L=120 source label, the fast-reference provenance, the two-node P=16 premise/inference, the GEMM sentence and the GPU job attribution. Replace the five-flow-through confirmation budget with a protocol-compliant plan or label it explicitly as a non-confirmation throughput burn-in. Independent review is pending; the executor does not self-approve.
