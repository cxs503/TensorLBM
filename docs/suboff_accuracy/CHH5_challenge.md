[锚点=LBM-SUBOFF-BENCH] suboff-acc CH-H5-r3: cross-model challenge of the H5-r2 geometry-fidelity lane (stair vs BFL, L=60/90/120, Re=1e3) - independently recompute, reproduce two pairs on the compute queue, and try to refute every headline claim (third attempt)

**DONE — 4 CONFIRMED / 1 REFUTED / 1 UNVERIFIABLE; archived raw-force recomputation is exact to roundoff, while queue reproduction is UNVERIFIABLE because all four staged jobs failed before simulation.**

## 1. Case introduction

This review challenges the H5-r2 comparison of half-way stair-step bounce-back and Bouzidi interpolated bounce-back (BFL) for the SUBOFF bare-hull AFF-1-inspired geometry. The reviewed matrix is Re=1e3, Ma=0.1, L=60/90/120, D3Q19 BGK, float32, with the same analytic voxel mask and analytic wetted-area normalization in both arms. The L=120 arms use a z-midplane half-domain and reconstruct force as `2 F_upper - F_center`.

The decision is whether each H5-r2 headline is supported by the raw evidence strongly enough to enter the SP1 error budget. This is an audit of relative stair/BFL sensitivity at Re=1e3; it is not a comparison with the frozen AFF-1 experimental anchor at Re=1.1647e7.

## 2. Methods

- Independently parsed the six canonical raw force histories and recomputed C_T as the sample mean.
- Recomputed the protocol stationarity triple from complete non-overlapping flow-through block means: half-window mean difference, block-mean linear trend, and Student-t 95% half-width. Warmup and sample-fraction contracts were checked separately.
- Recomputed `Delta(L)=abs(C_T_stair-C_T_BFL)/C_T_BFL` and the signed difference directly from raw-force means.
- Independently implemented natural-log OLS, residuals, Student-t slope intervals, leave-one-out refits, linear Delta(L), and a profiled intercept-power model `Delta=a+b(L/L0)^p`.
- Audited all invalid/partial/variant artifacts without importing the reviewed H5-r2 analysis modules.
- Attempted four queue reproductions with the unchanged merged runner. The staged local trees contained only the job script, so the runner was absent; all jobs failed rc=2 before simulation. The stop rule was applied and no retry was made.
- Ran an independent L=20, 40-step full/half implementation check for stair and BFL as a limited K5 test.

## 3. Results

### 3.1 Claim adjudication

| Claim | Verdict | Independent result |
|---|---|---|
| K1 stationarity | CONFIRMED | 6/6 primary runs stationary; all sampling contracts pass; reported metrics reproduced to roundoff. |
| K2 Delta(L) and sign flip | CONFIRMED | 0.192350%, 1.952520%, 0.732299%; signed L=120 difference -0.732299%. |
| K3 free fit and inference | REFUTED | Slope +2.177264 and R² 0.424782 confirmed; 'no finite critical L' inference not supported. |
| K4 Cb check | CONFIRMED | 2.41437%, 2.16373%, 2.48954%; all within 3%. |
| K5 half-domain force | UNVERIFIABLE | Identity valid under exact mirror symmetry; micro-check agrees within 0.0016%, but production-L full-domain equivalence not measured. |
| K6 variant evidence | CONFIRMED | Invalid/partial/diverged artifacts fail closed; even-grid backend comparison is historically valid but not final-grid isolation. |

### 3.2 Independent stationarity recomputation

| L | Wall | C_T | Half-window (%) | Trend (%) | CI95 (%) | Blocks | Stationary |
|---:|---|---:|---:|---:|---:|---:|---|
| 60 | stair | 0.0778414452431 | 0.000241074 | 0.000439793 | 0.000552427 | 8 | true |
| 60 | bfl | 0.0776920045093 | 0.000156196 | 0.000264416 | 0.000501178 | 8 | true |
| 90 | stair | 0.0775754201688 | 0.000433682 | 0.000554492 | 0.000580152 | 8 | true |
| 90 | bfl | 0.0760897522429 | 0.000118334 | 4.25081e-05 | 0.000249672 | 8 | true |
| 120 | stair | 0.0749811399455 | 0.000201798 | 0.000625389 | 0.000355092 | 8 | true |
| 120 | bfl | 0.0755342770192 | 0.000247165 | 0.000360087 | 0.000248167 | 8 | true |

The largest independent half-window difference is 0.000434%, the largest trend is 0.000625%, and the largest CI95 half-width is 0.000581%. These are far inside the frozen 2%/1%/1% gates.

### 3.3 Paired geometry difference

| L | C_T stair | C_T BFL | Delta (%) | Signed (%) |
|---:|---:|---:|---:|---:|
| 60 | 0.0778414452431 | 0.0776920045093 | 0.19235021 | 0.19235021 |
| 90 | 0.0775754201688 | 0.0760897522429 | 1.95252039 | 1.95252039 |
| 120 | 0.0749811399455 | 0.0755342770192 | 0.732299422 | -0.732299422 |

### 3.4 Fit challenge

| Quantity | H5-r2 | Independent |
|---|---:|---:|
| Free log-log slope | 2.17726402 | 2.17726402 |
| R² | 0.424781564 | 0.424781564 |
| Slope 95% interval | [-30.0151, 34.3697] | [-30.0151, 34.3697] |
| Leave-one-out slope interval | — | [-3.40893, 5.7158] |
| Leave-one-out finite critical L | — | 89.3679 |

The free-fit relative residuals span -44.7396% to 175.642%. Omitting L=60 gives slope -3.40893 and finite critical L=89.3679. The linear model has slope 8.99915e-05 and R²=0.0896385 with no positive 2% crossing. The intercept-power fit converges to an asymptote 1.34776% with no positive crossing. The absence of a finite critical L is therefore model-dependent, not established.

### 3.5 Geometry and variant audit

| L | Voxel Cb | Analytic Cb | Cb difference (%) | Delta (%) | Delta/Cb-error |
|---:|---:|---:|---:|---:|---:|
| 60 | 0.772780637 | 0.7919 | 2.41436582 | 0.19235021 | 0.079669 |
| 90 | 0.809034543 | 0.7919 | 2.16372566 | 1.95252039 | 0.902388 |
| 120 | 0.772185358 | 0.7919 | 2.48953683 | 0.732299422 | 0.294151 |

Cb error does not track Delta: L=90 has the smallest Cb error but the largest Delta, while L=60 has a larger Cb error but the smallest Delta. Both arms use the same voxel mask, so common volume error cannot explain the paired wall-treatment difference.

| Variant | Independent finding | Assessment |
|---|---|---|
| sah5r2_re1e3_L060_bfl_prewall_invalid.json | {"C_T": -0.19025878091922266, "physically_valid": false, "statistical_stationary": true} | Confirmed: statistical stationarity does not make a negative drag artifact physically valid. |
| sah5r2_re1e3_L060_stair_even.json | {"C_T": 0.07807833988393147, "relative_difference_to_final_odd_python": 0.0030432970514018983} | Confirmed as historical evidence only; it is not the final-grid canonical point. |
| sah5r2_re1e3_L060_stair_python.json | {"C_T": 0.07814467128010708, "relative_difference_to_even_c": 0.0008495492639087224} | Confirmed for the even-grid pair. It does not isolate backend error for the final odd grid because grid parity changed at the same time. |
| sah5r2_re1e3_L120_stair_partial_invalid.json | {"C_T": 0.07498129594998774, "block_count": 5, "relative_difference_to_final": 2.080582925448106e-06, "stationary": false} | Confirmed: low drift and CI do not override the eight-block requirement. |
| sah5r2_re1e5_L090_stair_diverged_invalid.json | {"C_T": null, "finite": false, "stationary": false} | Confirmed: nonfinite raw forces fail closed. |

### 3.6 Queue reproduction account

| Job | Run | Cores | Waited (s) | Wall (s) | rc | Result |
|---|---|---:|---:|---:|---:|---|
| cj18011 | chh5_re1e3_L060_stair | 32 | 32.5012 | 43.1559 | 2 | staging_missing_runner |
| cj18012 | chh5_re1e3_L060_bfl | 32 | 27.0551 | 43.0949 | 2 | staging_missing_runner |
| cj18013 | chh5_re1e3_L090_stair | 32 | 21.0671 | 43.0335 | 2 | staging_missing_runner |
| cj18014 | chh5_re1e3_L090_bfl | 32 | 15.9745 | 42.9644 | 2 | staging_missing_runner |

All four logs contain: `python3: can't open file 'tools/suboff_accuracy/h5r2_runner.py': [Errno 2] No such file or directory`. No simulation steps or force samples were produced. Queue reproduction is **UNVERIFIABLE**, not failed numerically and not passed.

### 3.7 K5 half-domain micro-check

| Wall | Full C_T | Half C_T | Relative difference (%) |
|---|---:|---:|---:|
| stair | 0.199249796903 | 0.199249174871 | 0.000312187167 |
| bfl | 0.151330564538 | 0.151328203233 | 0.00156036172 |

This L=20/40-step check has no stationarity confidence interval and cannot establish production-L=120 absolute-force equivalence. It supports implementation consistency only.

## 4. Figures

No PNG is committed because the public evidence policy for this lane permits JSON/Markdown only. The report uses numeric tables generated from `CHH5_recompute.json`, `CHH5_claims.json`, `CHH5_queue.json`, and `CHH5_k5_micro.json`; no number is hand-transcribed.

## 5. Notes, limitations, and applicability

- The independent recomputation uses the archived H5-r2 raw samples; it is not an independent solver run.
- Queue reproduction was blocked by a staging-path mismatch before any solver execution. The four failed jobs are invalid evidence and were not retried.
- K5 has an algebraic symmetry argument and a micro implementation check, but no production-L full-domain force comparison.
- Three points cannot establish a unique critical-L law. Leave-one-out and alternative models are highly sensitive to the omitted point.
- The Re=1e5 spot check diverged. Re=1e3 geometry sensitivity must not be extrapolated to Re=1.1647e7: boundary-layer resolution, effective viscosity, and wall-model sensitivity change with Re.
- Cb within 3% is a necessary geometry sanity check, not a drag-accuracy validation.

## 6. SP1 error-budget inputs

| Item | Grade | Value/use |
|---|---|---|
| Re=1e3 stair/BFL sensitivity at L=60/90/120 | A | Local same-configuration paired sensitivity only; do not treat as experimental error. |
| Re=1e3 stationarity of six primary runs | A | Supports internal reproducibility of the paired comparison. |
| Geometry term at Re=1.1647e7 | B | WITHHELD/unknown. Cross-Re extrapolation is not supported: the Re=1e5 spot check diverged, and boundary-layer resolution, effective viscosity, and wall-model sensitivity change with Re. |
| Critical-L inference | B | Do not put a critical L in the error budget. Add L=180/240 and repeated seeds or longer windows, then fit predeclared monotone/constrained models. |
| Half-domain absolute force at L=120 | B | Carry as a systematic unknown until a production-L full-domain force check is available. |
| Cb within 3% as drag validation | C | Insufficient alone. Add wetted-area, boundary-layer resolution, and paired force sensitivity checks. |

## 7. Error judgment

| Quantity | Baseline | Error | Explicit judgment |
|---|---|---:|---|
| Independent C_T and stationarity metrics | H5-r2 reported values | roundoff (relative differences ~1e-13 or smaller) | **<3%: yes**, but this checks arithmetic reproduction, not physics. |
| Delta(L) | H5-r2 reported values | roundoff | **<3%: yes** for archived-artifact reproduction. |
| Cb voxel vs analytic | Analytic Cb=0.7919 | 2.41437%, 2.16373%, 2.48954% | **<3%: yes** for all three. |
| Re=1e3 C_T vs experiment | No permitted Re=1e3 experimental baseline | not applicable | **<3%: not assessable**; no claim made. |
| Queue reproduction | H5-r2 reported values | no solver output | **<3%: not assessed; UNVERIFIABLE**. |
| Re=1.1647e7 geometry term | Frozen experimental anchor | no valid high-Re pair | **<3%: unknown/WITHHELD**. |

## 8. Reproduction commands

```bash
python3 tools/suboff_accuracy/chh5_recompute.py \
  --results-dir docs/suboff_accuracy/H5R2_results \
  --out-json docs/suboff_accuracy/CHH5_recompute.json
python3 tools/suboff_accuracy/chh5_build_claims.py \
  --results-dir docs/suboff_accuracy/H5R2_results \
  --recompute docs/suboff_accuracy/CHH5_recompute.json \
  --out docs/suboff_accuracy/CHH5_claims.json
python3 tools/suboff_accuracy/chh5_make_report.py
python3 -m pytest -q tools/suboff_accuracy/chh5_test_recompute.py
```

A valid queue reproduction must stage a full repository tree containing the unchanged `tools/suboff_accuracy/h5r2_runner.py`, then run, for example:

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/h5r2_runner.py \
  --re 1000 --ma 0.1 --L 60 --wall stair \
  --run-id chh5_re1e3_L060_stair \
  --out docs/suboff_accuracy/CHH5_data/chh5_re1e3_L060_stair.json \
  --threads 32 --backend python --source-commit 9a605ed6b
```

## 9. Accounting and completion levels

- Wall clock: approximately 8 minutes from the first CH-H5 commit to report draft; the full session remained far below the 6-hour budget.
- Tool calls: exact structured count was not instrumented; all shell/test evidence is in the session record.
- Queue jobs: 4 submitted, 4 failed before simulation, 0 retried; 128 requested core-slots in total, approximately 172.2 aggregate job-seconds.
- Tests: 8 passed, 1 third-party deprecation warning.

| Item | Level | Evidence |
|---|---|---|
| Archived raw-force recomputation | 已实测 | `CHH5_recompute.json`, `CHH5_claims.json` |
| Independent unit tests | 已实测 | `chh5_test_recompute.py` |
| K5 micro full/half check | 仅容器验证 | `CHH5_k5_micro.json` |
| Queue reproduction | 阻塞 | `CHH5_queue.json`; four rc=2 staging failures |
| Production-L full/half force check | 未做 | no valid full-domain L=120 run |
| High-Re geometry pair | 阻塞 | reviewed Re=1e5 stair artifact diverged |
| Independent approval | 未做 | coordinator review pending |

## 10. Disposition

**Request changes.** K1, K2, K4, and K6 are confirmed from the archived raw artifacts. K3's numerical fit is confirmed, but its headline inference should be narrowed to 'no finite critical L is identified by this three-point free fit'; the data do not exclude a finite critical L. K5 should be stated as an identity conditional on exact mirror symmetry, with production-L equivalence still unverified. Queue reproduction remains UNVERIFIABLE and must not be reported as a pass.

Executor verdicts are not self-approval. Independent verification by the coordinator remains pending.
