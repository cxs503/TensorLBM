# [锚点=LBM-SUBOFF-BENCH] suboff-acc CH-H7: cross-model challenge of the H7 lane - independently recompute and try to refute every headline claim, adjudicate CONFIRMED / REFUTED / UNVERIFIABLE (container-only)

## 1. Disposition

**Request changes to the H7 report, while retaining its central no-stationary-result conclusion.** The independent challenge returns **9 CONFIRMED / 6 REFUTED / 2 UNVERIFIABLE** across 17 headlines.

The material defects are: (i) `ALL operators diverge` is false as written because the cumulant records have no completed result; (ii) the reported 13.9% H7 half-window value is computed from friction only, not total C_T; (iii) the H7 stationarity routine omits the warm-up and sample-window gates; and (iv) the 0.012% conservative-force residual is bookkeeping, not physical closure. The 3.06 SGS ratio is arithmetically correct but is a level-specific checkpoint mean, not a global or physical resistance result.

## 2. Case, geometry, and frozen criteria

| item | value | source |
|---|---:|---|
| hull | bare hull, axisymmetric S0/AFF-1 geometry | `src/tensorlbm/suboff_cad.py` |
| model length | 4.356 m | `benchmarks/LBM-SUBOFF-BENCH/case.json` |
| H7 diagnostic grid L=90 | 180 x 68 x 68 = 832,320 cells; flow-through 3000 steps | independent recomputation |
| H7 diagnostic grid L=40 | 80 x 30 x 30 = 72,000 cells; flow-through 1333 steps | independent recomputation |
| H7 analytic area | 2557.68 lu^2 recorded; 2557.677009 lu^2 recomputed | two-route quadrature |
| H7 voxel exposed-face area | 3510 lu^2 | independent voxelization |
| frozen anchor | Re = 1.1647e7, C_T_exp = 0.003142, gate <= 5% | `benchmarks/LBM-SUBOFF-BENCH/case.json` |
| H7 diagnostic Reynolds numbers present | Re = 1e5 only | checked-in H7 results |

H7 is a stability/operator diagnostic at Re = 1e5, not an anchor-accuracy campaign. No H7 C_T is admitted as a physical resistance result.

## 3. Independent method

1. Reimplemented the protocol section-4 triad without importing any H7 lane module: at least two warm-up flow-throughs, a post-warm-up window of at least 20% of the run, total-C_T two-half mean difference <= 2%, second-half trend <= 1%, and at least eight complete flow-through blocks with Student-t CI95 <= 1%.
2. Reconstructed the analytic bare-hull wetted area by surface-of-revolution quadrature in lattice units and by physical-area/cell-size scaling; independently voxelized the same profile and counted exposed faces.
3. Recomputed H7 counts, divergence grouping, C_T/reference ratios, and normalization sensitivity from the checked-in result JSON.
4. Recomputed the conservative-force residual and component cancellation from the frozen link-force evidence and the BFL bookkeeping definition.
5. Recomputed SGS viscosity as `nu_mol=(tau-0.5)/3`, `nu_eddy=(mean_tau-tau)/3`, and `nu_eddy/nu_mol` for every level.
6. Recomputed all four existing benchmark stationarity triads from their raw `ct_time_series`, then changed warm-up windows and CI thresholds.

## 4. Claim-by-claim adjudication

| ID | verdict | grade | headline |
|---|---|---|---|
| C01 | **CONFIRMED** | A | No H7 run reaches the stationary gate. |
| C02 | **REFUTED** | A | ALL operators diverge at Re 1e5/1e6. |
| C03 | **CONFIRMED** | A | The observed stability order is MRT > BGK. |
| C04 | **UNVERIFIABLE** | C | The divergence is a setup property, not a single-operator bug. |
| C05 | **REFUTED** | A | The non-diverged H7 run has a total-C_T half-window difference of 13.9%. |
| C06 | **CONFIRMED** | A | The non-diverged H7 C_T = 0.01675 is about 5 times the experimental reference. |
| C07 | **CONFIRMED** | A | Operator/closure dispersion is not computable and the H7 <3% hypothesis is not testable on this setup. |
| C08 | **CONFIRMED** | A | The Smagorinsky coefficient ladder was not run. |
| C09 | **CONFIRMED** | A | All four existing benchmark runs are not stationary. |
| C10 | **REFUTED** | A | The H7 tool implements the frozen protocol section-4 stationary triad. |
| C11 | **UNVERIFIABLE** | C | Cumulant is theoretically best-conditioned and should be the first candidate after a stability fix. |
| C12 | **CONFIRMED** | A | The conservative-force algebraic closure residual is 0.012%. |
| C13 | **REFUTED** | A | The 0.012% algebraic residual certifies physical force closure. |
| C14 | **CONFIRMED** | A | The Cs=0.20 checkpoint has a mean SGS/molecular viscosity ratio of 3.06 on the first refined level. |
| C15 | **REFUTED** | A | The 3.06 ratio means SGS viscosity is 3.06 times molecular viscosity globally and everywhere. |
| C16 | **REFUTED** | A | The Cs=0.20 3.06 ratio is a physical resistance result. |
| C17 | **CONFIRMED** | B | Cs=0.10 is the least-dissipative Smagorinsky continuation candidate among the tested coefficients. |

Full original values, recomputed values, relative differences, methods, and evidence paths are in `docs/suboff_accuracy/CHH7_claims.json`.

## 5. Recomputed numbers

| quantity | original / recorded | independent | relative difference | verdict |
|---|---:|---:|---:|---|
| L=90 analytic area (lu^2) | 2557.68 | 2557.677009 | -0.000117% | CONFIRMED |
| L=90 voxel area (lu^2) | 3510 | 3510 | 0% | CONFIRMED |
| non-diverged H7 C_T / C_T_exp | 5.0 | 5.330999363 | 6.619987% | CONFIRMED arithmetic |
| non-diverged H7 C_T error | n/a | 433.099936% | n/a | invalid run |
| conservative-force algebraic residual | 0.012% | 0.011972% | -0.229404% | CONFIRMED arithmetic |
| Cs=0.20 level-1 mean SGS/molecular ratio | 3.06 | 3.061530439 | 0.050014% | CONFIRMED arithmetic |

### Benchmark stationarity from raw series

| run | post-warm-up mean C_T | two-half difference | trend | complete FTT blocks | CI95 | verdict |
|---|---:|---:|---:|---:|---:|---|
| S0-A1 | 0.08798992992 | 22.365572% | 15.392834% | 0 | n/a | not stationary |
| S0-A1-G0 | 0.09302989085 | 18.535988% | 80.693950% | 0 | n/a | not stationary |
| S0-A3 | 0.08563190568 | 25.006904% | 183.183006% | 0 | n/a | not stationary |
| S0-A5 | 0.06571920015 | 90.822581% | 261.432631% | 0 | n/a | not stationary |

### Conservative-force closure interpretation

- Recorded algebraic residual: 0.000119724714786 = 0.011972%.
- Mean normal/tangential cancellation amplification: 92.37359595x.
- Stationary-interpolation/moving-wall-correction cancellation amplification: 26280.94637x.
- Source-corrected observer difference: 0.017541%; this is a different diagnostic and is not the 0.012% residual.
- Evidence `physical_validation`: `false`.

The 0.012% value is the norm of an algebraic bookkeeping residual divided by the norm of the small total link impulse. It does not bound errors in physical pressure or shear. Large cancelling components make the relative residual small while component interpretation remains rejected.

### SGS viscosity interpretation

| level | cells | molecular viscosity | mean eddy viscosity | mean ratio | maximum ratio | effective/molecular mean |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,645,000 | 5.4e-05 | 1.459187794e-05 | 0.2702199618 | 183.6242834 | 1.270219962 |
| 1 | 824,832 | 0.000108 | 0.0003306452874 | 3.061530439 | 50.02746281 | 4.061530439 |
| 2 | 2,425,920 | 0.000216 | 0.0003501268773 | 1.620957765 | 15.39035749 | 2.620957765 |

The headline 3.06 is level 1's mean ratio at step 2400. It is not global, not a pointwise maximum, and not an effective-viscosity ratio. The level maximum is 50.02746281 and the mean effective/molecular ratio is 4.061530439. The source status is `numerically_healthy_not_physically_admitted` at 2400 steps (1.6 convective times), so it is not a physical resistance result.

## 6. Refutation attempts

| ID | test | result | effect on conclusion |
|---|---|---|---|
| R1 | normalization: analytic wetted area versus voxel exposed-face area | C_T 0.01675 -> 0.012205453; error 433.099936% -> 288.461266%; area excess 37.233743% | The numeric C_T changes by 27.13%, but the run remains invalid and hundreds of percent from the reference; the no-accuracy-result conclusion is unchanged. |
| R2 | relax CI95 gate from 1% to 5% | all four raw benchmark runs have zero complete post-warm-up FTT blocks; CI95 remains undefined at both 1% and 5% | All benchmark runs still fail because they have zero complete post-warm-up flow-through blocks; the H7 non-diverged run also has no CI95. |
| R3 | half-window gate 2% -> 5% -> 15% | H7 friction half-difference 13.863233%; benchmark total-C_T range 18.535988% to 90.822581% | The H7 friction diagnostic would pass a 15% gate, but warm-up and block-count gates still fail; every benchmark total-C_T half difference exceeds 15%. |
| R4 | sample-window sensitivity on raw benchmark series | warm-up 0/300/600/900 steps: all four windows remain non-stationary with zero complete FTT blocks | Warm-up choices 0, 25%, 50%, and 75% all remain non-stationary. H7 window sensitivity is not independently runnable because its raw series is absent. |
| R5 | repository counterexample configurations | benchmark 4/4 non-stationary; SGS status `numerically_healthy_not_physically_admitted` | The existing benchmark independently reproduces the stationarity failure; the healthy SGS checkpoint shows that numerical health alone does not establish physical accuracy. |
| R6 | closure normalization: residual relative to resultant versus component cancellation | cancellation 92.373596x and 26280.946x | The 0.012% bookkeeping residual coexists with 92.37x normal/tangential cancellation and 26280.95x interpolation/correction cancellation; physical closure remains refuted. |
| R7 | SGS normalization: level mean versus level maximum and effective viscosity | level-1 mean 3.0615304, maximum 50.027463, effective/molecular 4.0615304 | The 3.06 arithmetic is confirmed, but the global/everywhere interpretation is refuted. |

## 7. Inputs for SP1

| item | grade | permitted use |
|---|---|---|
| H7 operator/closure sensitivity | A | error-budget status = unknown; no stationary same-configuration C_T pair exists |
| Existing benchmark stationarity | A | 4/4 raw series fail the frozen stationarity gate |
| 0.011972% conservative-force residual | A | bookkeeping diagnostic only; exclude from physical error budget |
| 3.06153 level-1 mean SGS/molecular ratio | A | checkpoint viscosity diagnostic only; not a resistance error |
| 37.23% analytic/voxel area difference | B | cross-configuration normalization risk; freeze one area convention before comparing C_T |
| cumulant first-candidate recommendation | C | hypothesis only; requires a completed same-configuration run |

### Distinguishing experiments to request

- Run BGK, MRT, and cumulant on one stable same-grid setup with raw per-step total C_T, at least two warm-up flow-throughs and eight post-warm-up flow-through blocks.
- Repeat the Smagorinsky coefficient ladder on that stationary setup with the area convention fixed and run order interleaved or randomized.
- For force closure, retain raw link components and the control-volume plus wall-shear balance over a stationary window; report both residual/resultant and component cancellation.
- For SGS, audit level-resolved mean and maximum eddy viscosity at a stationary checkpoint and measure the actual C_T sensitivity.

## 8. Reproduction

```bash
python3 -m pytest tools/suboff_accuracy/chh7_test_recompute.py -q
python3 tools/suboff_accuracy/chh7_recompute.py --out docs/suboff_accuracy/CHH7_claims.json
python3 tools/suboff_accuracy/chh7_report.py --out docs/suboff_accuracy/CHH7_challenge.md
```

The tests include a flat positive control, ramp/oscillation/short-window/nonfinite counterexamples, two-route area quadrature, independent voxel area, raw benchmark recomputation, closure cancellation, and SGS ratio reconstruction.

## 9. Resource and tool-call account

| account | value |
|---|---:|
| remote solver jobs | 0 |
| cluster submissions | 0 |
| remote node-hours | 0 |
| local solver campaigns | 0 |
| local pytest invocations | 6 (five development red/green iterations plus one final run) |
| final pytest result | 19 passed |
| wall clock from P0 commit to report generation | 6.34 min |
| report generated (UTC) | 2026-12-30T02:56:25.224359+00:00 |

All computation was container-only arithmetic over checked-in evidence. No queue, production service, or remote process was used.

## 10. Limits, checks not run, and completion status

- H7 raw per-step C_T series is not checked in; the 13.9% value cannot be independently reconstructed as total C_T.
- No stationary operator/closure comparison was run.
- No Re = 1e6 H7 result is present.
- No full repository test suite was run; only the new focused tests were used.
- Independent verification: **pending coordinator review**; the executor does not self-approve.

| level | status | evidence |
|---|---|---|
| P0 scope/evidence read | done | `docs/suboff_accuracy/CHH7_scope.md` |
| P1 independent tools/tests/claims | done | `tools/suboff_accuracy/chh7_*.py`, `docs/suboff_accuracy/CHH7_claims.json` |
| P2 report/blackboard/site check | done | this file and shared findings note |
| remote confirmation runs | not run | outside container-only scope |
| independent review | pending | coordinator |

**Headline:** DONE — 9 H7/closure/SGS headlines confirmed, 6 refuted, 2 unverifiable; no H7 run is stationary, 0.012% is bookkeeping only, and 3.06153 is a level-1 checkpoint mean.
