# [锚点=LBM-SUBOFF-BENCH] suboff-acc H5-r2: geometry fidelity of SUBOFF drag - stair-step vs Bouzidi wall treatment, C_T convergence across L=60/90/120 at Re=1e3 (second attempt, platform compute queue)

Generated: 2026-12-30T15:47:30.728914+00:00

**Status: pending independent review.** The executor does not approve its own result.

## 1. Case introduction

The DARPA SUBOFF bare hull is an axisymmetric body of revolution with `L/D = 8.57`.  This study isolates the wall-treatment/geometry contribution to total drag by comparing half-way stair-step bounce-back with Bouzidi interpolated bounce-back (BFL) on the same analytic voxel mask.

| Re | Ma | L | Wall | Domain | C_T | Stationary | Half-window difference (%) | 95% CI half-width (%) |
|---:|---:|---:|---|---|---:|---|---:|---:|
| 1000 | 0.1 | 60 | bfl | full | 0.077692 | True | 0.000156196 | 0.000501178 |
| 1000 | 0.1 | 60 | stair | full | 0.0778414 | True | 0.000241074 | 0.000552427 |
| 1000 | 0.1 | 90 | bfl | full | 0.0760898 | True | 0.000118334 | 0.000249672 |
| 1000 | 0.1 | 90 | stair | full | 0.0775754 | True | 0.000433682 | 0.000580152 |
| 1000 | 0.1 | 120 | bfl | half-symmetry | 0.0755343 | True | 0.000247165 | 0.000248167 |
| 1000 | 0.1 | 120 | stair | half-symmetry | 0.0749811 | True | 0.000201798 | 0.000355092 |

## 2. Method

D3Q19 BGK is used with `u_in = Ma/sqrt(3)`, `nu = u_in L/Re`, and `tau = 3 nu + 0.5`.  The domain is `3L x 0.8L x 0.8L`.  Both wall treatments use the same analytic bare-hull mask.  Cross-grid counts are odd and centred on the hull.  L=120 uses a z-midplane symmetry half-domain with force reconstruction `2 F_upper - F_center`; the physical domain is unchanged.  BFL distances are computed by bisection against the analytic SUBOFF surface, with spurious far-field-face links excluded.  Total x force is measured with an interior control volume after wall/boundary operators and normalized by `0.5 rho0 u_in^2 S_analytic`, where `S_analytic` is the surface-of-revolution wetted area.

Each run starts sampling after at least two flow-through times and targets eight complete one-flow-through blocks.  The stationarity criteria are half-window drift <=2%, linear trend <=1%, and Student-t 95% half-width <=1%.

### 2.1 Geometry validation

| L | L/D | B/D | Voxel Cb | Analytic Cb | Cb difference (%) | Within 3% |
|---:|---:|---:|---:|---:|---:|---|
| 60 | 8.57 | 1 | 0.772781 | 0.7919 | 2.41437 | True |
| 90 | 8.57 | 1 | 0.809035 | 0.7919 | 2.16373 | True |
| 120 | 8.57 | 1 | 0.772185 | 0.7919 | 2.48954 | True |

## 3. Results

### 3.1 Paired geometry difference

`Delta(L) = abs(C_T_stair - C_T_BFL) / C_T_BFL`.

| Re | L | C_T stair | C_T BFL | Delta (%) | Signed stair-BFL (%) | Both stationary |
|---:|---:|---:|---:|---:|---:|---|
| 1000 | 60 | 0.0778414 | 0.077692 | 0.19235 | 0.19235 | True |
| 1000 | 90 | 0.0775754 | 0.0760898 | 1.95252 | 1.95252 | True |
| 1000 | 120 | 0.0749811 | 0.0755343 | 0.732299 | -0.732299 | True |

### 3.2 Log-log fit

log-log Delta(L): o = measured, - = free log-log fit
                        o                 
                                          
                                          
                                          
                                          
                                          
                                         o
                                          
                                          
                                          
                                          
                                          
                                          
                                          
o                                         
L ticks: 60 90 120

- Free-fit slope `p = 2.17726`, R-squared = `0.424782`.
- Slope 95% interval: `[-30.01514788378391, 34.36967592529369]`.
- Critical L at 2%: `—`; 95% interval `—`.
- Fixed `p=-1` critical L: `45.8573`; 95% interval `[-255.49859537344773, 347.21318808411104]`.
- Hypothesis checks: `{"critical_L_median_ge_120": false, "measured_delta_at_L120_le_2pct": true, "slope_ci95_includes_minus_one": true}`.

### 3.3 High-Reynolds-number spot check

Not measured. The Re=1e5 stair arm diverged during warmup and the paired BFL arm was canceled; no Delta or extrapolation is claimed.

## 4. Figures

The platform report embeds a C_T/Delta comparison figure and an L=60 mid-plane velocity-magnitude cloud map generated from the committed JSON field slices.  Public-repository evidence is restricted to JSON/Markdown, so PNG files are not committed.

## 5. SP1 error-budget recommendation

The measured Re=1e3 geometry/wall-treatment sensitivities are L=60: 0.19235%, L=90: 1.95252%, L=120: 0.732299%. They do not support an O(1/L) decay law, and the 2% threshold is already met at L=60; therefore the frozen claim that L>=120 is required is falsified by these runs. For the SP1 main anchor at much higher Re, write the geometry term as WITHHELD/unknown pending a stable high-Re pair rather than extrapolating these values. Prefer BFL for production because it removes the stair-step wall-location bias; carry the Re=1e3 Delta values only as a local sensitivity bound. Cells x steps are identical for the two arms; BFL adds boundary-link interpolation work, quantified in the cost table.

## 6. Cost and reproducibility

| Run | Cells | Steps | Wall time (s) | Cell-steps | Threads |
|---|---:|---:|---:|---:|---:|
| sah5r2_re1e3_L060_bfl | 432180 | 31198 | 434.647 | 13483151640 | 32 |
| sah5r2_re1e3_L060_stair | 432180 | 31198 | 768.491 | 13483151640 | 32 |
| sah5r2_re1e3_L090_bfl | 1438830 | 46807 | 2223.59 | 67347315810 | 32 |
| sah5r2_re1e3_L090_stair | 1438830 | 46807 | 2311.4 | 67347315810 | 32 |
| sah5r2_re1e3_L120_bfl | 1711080 | 62395 | 2505.27 | 106762836600 | 32 |
| sah5r2_re1e3_L120_stair | 1711080 | 62395 | 1768.7 | 106762836600 | 32 |

Job identifiers, queue wait times, return codes, and core accounting are recorded in the platform report and shared ledger; they are omitted from this public repository.

Reproduce one run with:

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/h5r2_runner.py \
  --re 1000 --ma 0.1 --L 60 --wall stair \
  --run-id sah5r2_re1e3_L060_stair \
  --out docs/suboff_accuracy/H5R2_results/sah5r2_re1e3_L060_stair.json \
  --threads 32 --source-commit <commit>
```

Recompute all tables and the fit with:

```bash
python3 tools/suboff_accuracy/h5r2_analyze.py \
  --results-dir docs/suboff_accuracy/H5R2_results \
  --out-json docs/suboff_accuracy/H5R2_fit.json \
  --out-md docs/suboff_accuracy/H5R2_geometry_fidelity.md
```

## 7. Limitations and error judgment

There is no experimental reference at Re=1e3 in the permitted source files, and the Re=1e5 arm did not produce a valid pair.  Therefore no relative error to experiment is claimed.  The explicit 2% question is answered only against the paired BFL value, not against experiment.

**Explicit error judgment:** absolute C_T versus experiment is not assessed (<3% answer: not applicable, no permitted baseline). For the geometry/wall-treatment term versus BFL, the measured Delta values are reported above; the 2% criterion is evaluated directly from those values and is not an experimental-validation claim.

The three-point log-log fit has one residual degree of freedom.  Its critical-L interval is correspondingly wide and must not be replaced by a point estimate.  Domain blockage, finite Re, and the common voxel mask remain shared limitations of both arms.

## 8. Invalid and partial evidence

| Artifact | Status | Reason |
|---|---|---|
| sah5r2_re1e3_L060_bfl_prewall_invalid.json | ok | force observed before BFL momentum transfer |
| sah5r2_re1e3_L120_stair_partial_invalid.json | partial | wall_budget |
| sah5r2_re1e5_L090_stair_diverged_invalid.json | ok | nonfinite force history / diverged |

## 9. Completion level

| Item | Level | Evidence |
|---|---|---|
| Re=1e3 L=60/90/120 stair+BFL | 已实测 | H5R2_results/*.json |
| Log-log fit and 2% judgment | 已实测 | H5R2_fit.json |
| Re=1e5 L=90 spot check | 阻塞 | H5R2_results/*diverged_invalid.json |
| Optional L=180 pair | 未做 | not run; primary matrix and budget prioritized |
| Container helper smoke | 仅容器验证 | h5r2_test_runner.py; shared ledger smoke rows |
| Independent review | 阻塞 | pending external reviewer |
