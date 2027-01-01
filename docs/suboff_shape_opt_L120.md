# [锚点=C3-AD-OPT120] feat(ad): run the SUBOFF shape-optimisation loop at full scale on the production grid, evaluate the optimised shape with the forward-only fast path and re-check it at L=240

**BLOCKED — The L=120 loop completed 8 iterations and the stable forward-only L=120 comparison showed a 0.307929% drag reduction, but the L=240 re-check hit the 5400 s job limit at 1540/1480 steps and was cancelled after the 8 node-hour budget was exhausted; no two-grid conclusion is claimed.**
**Evidence update (2027-01-01).** A [later audit](evidence/adapp_1231_2357_79/REPORT.md)
recomputed the original L=120 force samples. The historical 0.31% reduction
below uses the full run, including the initial transient. The last
flow-through yields a 0.62% increase under the audit's analysis window.
The [collector correction](evidence/theme_adapp_1231_2347_74/REPORT.md)
uses the final 20% of steps and yields a 1.01% increase on the same archived
samples. The two tail windows answer different averaging questions and
agree on the direction. The two-grid result remains unresolved. The original
report and result rows are retained for provenance.

## 1. Case, decision and repository boundary

This experiment closes the remaining full-scale evidence gap in the existing SUBOFF shape-optimisation path.  The production grid at `L=120` has `252 x 252 x 720 = 45,722,880` cells; the `L=240` re-check has `504 x 504 x 1440 = 365,783,040` cells.  The physical and numerical case is the repository's unchanged SUBOFF configuration: `Re=1000`, `u_in=0.06`, `tau=0.5216`, soft-boundary width `epsilon=0.5`, fp32 flow state, 16 z slabs, and 37 threads per slab on the full-node runs (the 256-core timing control used 16 threads per slab).  The differentiable path uses the module's fp64 SDF map; the formal evaluation uses only the unchanged forward-only fast path.

The decision is whether the shape produced by the `L=120` projected-gradient loop reduces drag relative to the baseline shape, and whether the direction survives the `L=240` re-check.  The alternatives are: (a) a resolved reduction at both grids, (b) no resolved reduction, or (c) an unresolved or contradictory result caused by gradient, stability, finite-window, or volume-constraint effects.

This work belongs in TensorLBM because it supplies solver-local, reproducible benchmark evidence for an existing numerical capability.  It does not change a public API, a cross-repository contract, the optimiser, the sharded differentiable step, the fast path, or any existing test assertion.  The only additions are this report, evidence JSON files, a site-neutral job script, and an evidence collector.

## 2. Predeclared experiment design

### 2.1 Hypothesis and metrics

* Primary hypothesis: the optimised shape lowers the window-averaged drag coefficient relative to the baseline at fixed baseline wetted area.
* Primary metric: `C_D = mean(fx) / (0.5 rho0 u_in^2 S_ref)`, with one fixed baseline `S_ref` per grid for both shapes.  This prevents a shape-dependent denominator from masquerading as a drag improvement.
* Secondary metrics: displaced-volume relative error `dv = V/V0 - 1`, scaled gradient norm, accepted line-search step, AD wall time, peak RSS, repeat spread, and force-history stability.
* Gradient gate: every nonzero audited gradient must agree with central differences to better than 15% relative error.  Parameters that are identically zero in both methods are reported as zero, not as a validation of sensitivity.

### 2.2 Stability criterion (fixed before evaluation)

For each forward-only force history, the analysis window is the last 20% of steps.  The window is split into four contiguous sample blocks.  A case is **stable** only if both conditions hold:

1. the largest adjacent relative change between block-mean forces is `< 1%`;
2. the linear-fit `R^2` over the window is `< 0.25`, rejecting a dominant monotonic drift while allowing the production solver's small period-2 force oscillation.

At least 16 samples are required in the window; otherwise the status is `not_assessed`.  Every evaluation row reports the exact window, block means, maximum block change, and `R^2`.  An unstable or unassessed case is not used to support the headline conclusion.  The short `W=20` optimisation windows are gradient diagnostics, not steady-state stability evidence.

### 2.3 Baseline, controls and repetitions

The baseline and optimised shape are run from rest with the same fast-path code, grid, step count, logging interval, rank count, and thread count.  Each shape has two repeats at each grid.  The run order is baseline repeat 1, optimised repeat 1, baseline repeat 2, optimised repeat 2; jobs are submitted without node pinning.  The node batch is classified from `MemTotal` at the start of every job and copied into every evidence JSON.  Results from different batches are not pooled into a performance claim.

The predeclared run length is 4000 steps, i.e. two 2000-step flow-throughs, with force logging every 20 steps.  This length is sufficient for the last-20% criterion in the existing baseline history and keeps every job below the 5400 s limit.  The optimisation starts from the deterministic 4000-step baseline field.  The loop targets 8 iterations, with 4 as the minimum useful record; early stopping is retained as a negative result.

### 2.4 Thresholds and stopping rules

* Volume feasibility: `|dv| <= 0.01` for every accepted optimisation step.
* Optimiser: projected gradient, `alpha0=0.02`, one backtrack, `W=20`, 8 iterations.  The window is selected after the timing job using the measured AD time and memory; any deviation is recorded.
* A drag reduction is called **resolved** only when `Delta C_D > 0` at both `L=120` and `L=240`, all eight evaluation histories are stable, and the magnitude exceeds the larger repeat spread.  Otherwise the result is reported as no resolved reduction or unresolved.
* Each remote job is limited to 5400 s.  The total run-time budget is 8 node-hours; queue wait and run wall time are recorded separately.
* Tunnel or queue unavailability for two continuous hours, budget exhaustion, or an unrecoverable numerical failure ends the campaign with the evidence already obtained.

### 2.5 Confounders and interpretation limits

The main confounders are node batch, background load, repeat noise, the period-2 force oscillation, finite-window gradient bias, and the linearised volume projection.  Two repeats provide a descriptive spread, not a confidence interval.  A direction that agrees at two grids is stronger evidence than a single-grid percentage, but it is still a numerical benchmark at the stated Reynolds number and grid, not experimental validation.  For the force-only `L=240` runs, the baseline discrete wetted area and volume are scaled from the measured `L=120` geometry by the grid-refinement factors; the optimised/baseline volume ratio comes from the module's independent revolved-hull measure.  This avoids a memory-heavy full-grid geometry voxelisation that is not needed for the drag comparison.

## 3. Methods and job design

| stage | job-id prefix | purpose | planned output |
|---|---|---|---|
| timing | `opt120_time_` | one `L=120`, `W=20` sharded AD step plus a short fast-path timing run | `timing.json` |
| audit | `opt120_audit_` | deterministic baseline field, AD gradients versus central differences | `audit.json` |
| loop | `opt120_loop_` | deterministic baseline field, 8-iteration projected-gradient loop | `loop.json` |
| evaluation | `opt120_eval120_` | two baseline and two optimised fast-path runs | `eval_L120.json` |
| re-check | `opt120_eval240_` | two baseline and two optimised fast-path runs | `eval_L240.json` |

Every job starts by recording `MemTotal`, affinity, and the slow/fast batch classification.  The job script is site-neutral; the local execution copy only supplies the interpreter path.  No solver source is modified.

## 4. Timing account

The full-node timing run classified the node as the fast batch: `MemTotal = 525.337` decimal GB, affinity `592` CPUs.  At `L=120`, `W=20`, 16 ranks and 37 threads per rank, the sharded AD step took `1.921184` s with peak RSS `18631.434` MB.  The unchanged fast path averaged `437.192` ms/step over 200 steps.  The predeclared `W=20`, 8-iteration, one-backtrack loop was retained.

The later `L=240` measurement showed that this timing did not predict the fine-grid cost: the partial baseline runs averaged approximately `3506.5` ms/step, implying about `3.90` node-hours for one 4000-step case.  This scaling error is the direct cause of the blocked re-check.

### Timing

| quantity | value |
|---|---:|
| batch | fast |
| MemTotal (decimal GB) | 525 |
| AD W=20 step (s) | 1.92118 |
| AD peak RSS max (MB) | 18631.4 |
| fast-path step (ms) | 437.192 |
| fast-path stability | not_assessed |

## 5. Gradient audit

The audit ran on the fast batch with 16 ranks and 16 threads per rank.  Its 4000-step baseline field is stable: the last-20% window is steps 3220-4000, maximum adjacent block-mean change is 0.2939%, and linear `R^2 = 0.020252`.

At `W=20`, the objective is `J = 0.102960579097` and the AD step takes 36.067368 s with peak RSS 17776.656 MB.  The largest finite-difference relative error over all nonzero audited gradients is 5.1841%, below the 15% gate.  `sail_scale` and `sail_x_mult` are zero in both methods and are reported as insensitive at this operating point.  Evidence: `docs/evidence/ad_opt120/audit.json`.

### Gradient audit

| W | J | AD s | peak RSS max (MB) | max FD rel. err |
|---:|---:|---:|---:|---:|
| 20 | 0.102961 | 36.0674 | 17776.7 | 0.0518413 |

## 6. Loop trajectory

The `L=120` loop completed 8 projected-gradient iterations on the fast batch.  The finite-window objective fell from `J = 0.102960579097` to `J = 0.092028886080` (10.6174% reduction); the corresponding window `C_D` fell from `0.102960579097` to `0.091937862337`.  The final displaced-volume error is `-0.9403%`, inside the +/-1% constraint.  All 8 updates were accepted.  The loop wall time was 988.200 s, excluding baseline-field generation.

The final multipliers are `r_over_l=0.057330475346`, `l_over_d_mult=0.987717389444`, `nose_len_mult=1.099380207031`, and `stern_len_mult=0.932833613633`; the other three remain 1.  These values are read directly from `loop.json` by the evaluation job.  Evidence: `docs/evidence/ad_opt120/loop.json`.

### Loop trajectory

| iter | J | C_D | volume rel. | grad norm | direction | alpha | accepted | AD s |
|---:|---:|---:|---:|---:|---|---:|---|---:|
| 0 | 0.102961 | 0.102961 | 0 | 1.20883 | steepest | 0.02 | armijo | 36.767 |
| 1 | 0.0986792 | 0.0985871 | -0.00945807 | 1.1009 | reduced | 0.02 | armijo | 33.1568 |
| 2 | 0.0973872 | 0.0972951 | -0.0094582 | 1.08967 | reduced | 0.02 | armijo | 32.595 |
| 3 | 0.0961685 | 0.0960764 | -0.0094582 | 1.07936 | reduced | 0.02 | armijo | 33.1019 |
| 4 | 0.0950195 | 0.0949274 | -0.00945807 | 1.06997 | reduced | 0.02 | armijo | 33.3596 |
| 5 | 0.0939629 | 0.0938708 | -0.00945833 | 1.06153 | reduced | 0.02 | armijo | 33.7796 |
| 6 | 0.0929686 | 0.0928765 | -0.00945735 | 1.05404 | reduced | 0.02 | armijo | 32.7891 |
| 7 | 0.0920444 | 0.0919528 | -0.00943016 | 1.0478 | steepest | 0.02 | armijo | 32.5951 |
| 8 | 0.0920289 | 0.0919379 | -0.00940252 | 1.04792 | - | - | final evaluation | 32.8223 |

Stop: ``

## 7. Forward-only evaluation

At `L=120`, both baseline repeats and both optimised repeats are stable.  The fixed-area baseline mean is `C_D = 0.309867703267` and the optimised mean is `C_D = 0.308913529411`.  Thus `Delta C_D = 0.000954173856`, a 0.307929% reduction.  The repeats are deterministic at the recorded precision (zero spread), but the effect is far smaller than the 10.6174% reduction in the finite-window loop objective.

The `L=240` re-check is **blocked**.  Baseline repeat 1 reached 1540 steps and repeat 2 reached 1480 steps before the 5400 s job limit; their last-20% windows are unstable or unassessed, with diagnostic mean `C_D` values 0.622650 and 0.643511.  These are transient fragments, not steady-state comparisons.  The optimised runs were cancelled after the node-hour budget was exhausted.  No `L=240` delta or direction is claimed.

### Forward-only evaluation, L=120

| case | repeat | steps | mean C_D | stable | window (steps) | max block change | linear R^2 | volume rel. |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| baseline | 1 | 4000 | 0.309868 | stable | 3220-4000 | 0.00293932 | 0.0202523 | - |
| baseline | 2 | 4000 | 0.309868 | stable | 3220-4000 | 0.00293932 | 0.0202523 | - |
| optimized | 1 | 4000 | 0.308914 | stable | 3220-4000 | 0.00262565 | 0.0197195 | -0.00940252 |
| optimized | 2 | 4000 | 0.308914 | stable | 3220-4000 | 0.00262565 | 0.0197195 | -0.00940252 |

Baseline mean C_D: 0.309868; optimized mean C_D: 0.308914.
Delta C_D (baseline - optimized): 0.000954174; relative improvement: 0.3079%; direction: decrease; all stable: True.

### Forward-only evaluation, L=240

| case | repeat | steps | mean C_D | stable | window (steps) | max block change | linear R^2 | volume rel. |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| baseline | 1 | 1540 | 0.62265 | unstable | 1240-1540 | 0.0836286 | 0.319887 | - |
| baseline | 2 | 1480 | 0.643511 | not_assessed | 1200-1480 | - | - | - |

Status: **BLOCKED**. Both 4000-step baseline runs hit the 5400 s limit at 1540/1480 steps; optimized runs were cancelled after the 8 node-hour budget was exhausted. No L=240 comparison is claimed.

## 8. Uncertainty and negative results

* The `L=120` repeats have zero spread because the fast path is deterministic at the recorded precision.  This is repeatability, not a confidence interval.
* The `L=120` steady-drag reduction is only 0.307929%, whereas the finite-window loop objective predicted 10.6174% (a factor of 34.5 larger).  The gradient audit passes the 15% gate and the final volume error passes the 1% constraint, so neither a failed gradient check nor a violated volume constraint explains the discrepancy.  Finite-window gradient bias and the difference between a window started from the baseline field and a formal run started from rest remain plausible, but this experiment does not separate them.
* The `L=240` baseline fragments are unstable or unassessed and no optimised `L=240` run completed.  The fine-grid re-check therefore cannot confirm or refute the small `L=120` direction.
* The `L=240` reference area and volume are scaled from the measured `L=120` discrete geometry by grid-refinement factors; the optimised/baseline volume ratio uses the module's revolved-hull measure.  This is adequate for a force comparison but is not a full-grid `L=240` geometry audit.
* No field cloud map is included because the formal evidence is force-based and field dumps would not change the predeclared drag decision.  The report instead includes loop and force-history comparison curves.  No experimental SUBOFF data are used, so no experimental error percentage is claimed.
* Explicit <3% judgment: the maximum AD-versus-finite-difference relative error is 5.1841%, which is **not <3%** but is below the task's 15% gradient gate.  The `L=120` baseline-to-optimised change is 0.307929%, which is **<3%** as an effect size, not as a validation error.  Repeat spread is 0%, also **<3%**.  The `L=240` error/effect judgment is **not assessed** because the runs are partial and unstable.  No experimental reference exists here, so no experimental error percentage is claimed.

## 9. Machine-time ledger

The campaign used approximately **9.902 run node-hours**, exceeding the 8 node-hour budget.  The overrun came from the unexpectedly high `L=240` step cost; after two baseline timeouts and cancellation of the optimised runs, no further compute was submitted.  Queue time and run time are separated in the ledger.  Failed full-grid geometry, scratch-capacity, empty-command, timeout, and cancellation attempts are retained rather than hidden.  Evidence: `docs/evidence/ad_opt120/jobs.json`.

### Machine-time ledger

| job | cores | nodes | waited s | wall s | run s | queue s (est.) | rc | batch | outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| opt120_audit_1 | 256 | 1 | 2710 | 2744 | 2488.17 | 221.828 | 0 | fast | success |
| opt120_eval120_base_r1_592 | 592 | 1 | 31.1 | 117.9 | 14.792 | 16.308 | 0 | fast | invalid_empty_command |
| opt120_eval120_base_r2_592 | 592 | 1 | 91.4 | 131.2 | 28.164 | 63.236 | 0 | fast | invalid_empty_command |
| opt120_eval120_baseline_r1_592 | 592 | 1 | 1947.6 | 2051.7 | 1944.74 | 2.856 | 0 | fast | success |
| opt120_eval120_baseline_r2_592 | 592 | 1 | 1925.1 | 2044.7 | 1929.84 | 0 | 0 | fast | success |
| opt120_eval120_optimized_r1_v4 | 592 | 1 | 2019.3 | 2047.4 | 2009.31 | 9.992 | 0 | fast | success |
| opt120_eval120_optimized_r2_v4 | 592 | 1 | 2019.6 | 2059.2 | 2010.22 | 9.38 | 0 | fast | success |
| opt120_eval240_base_r1_592 | 592 | 1 | 61.2 | 131.5 | 28.56 | 32.64 | 0 | unknown | invalid_empty_command |
| opt120_eval240_base_r2_592 | 592 | 1 | 61 | 116.3 | 13.504 | 47.496 | 0 | unknown | invalid_empty_command |
| opt120_eval240_baseline_r1_450_v2 | 592 | 1 | 32 | 70.8 | 20.848 | 11.152 | 0 | unknown | invalid_empty_command |
| opt120_eval240_baseline_r1_450b | 592 | 1 | 758.2 | 812.8 | 730.368 | 27.832 | 1 | unknown | oom_full_grid_geometry |
| opt120_eval240_baseline_r1_592 | 592 | 1 | 432 | 566.8 | 433.98 | 0 | 137 | unknown | oom_full_grid_geometry |
| opt120_eval240_baseline_r1_v3 | 592 | 1 | 5427.6 | 5463.8 | 5419.45 | 8.152 | 130 | fast | timeout_partial |
| opt120_eval240_baseline_r2_450 | 592 | 1 | 182.4 | 221.9 | 26.336 | 156.064 | 1 | unknown | scratch_capacity_failure |
| opt120_eval240_baseline_r2_450_v2 | 592 | 1 | 62.2 | 112.1 | 42.212 | 19.988 | 0 | unknown | invalid_empty_command |
| opt120_eval240_baseline_r2_592 | 592 | 1 | 380.7 | 528.8 | 381.096 | 0 | 137 | unknown | oom_full_grid_geometry |
| opt120_eval240_baseline_r2_v3 | 592 | 1 | 5427.5 | 5475.2 | 5418.85 | 8.652 | 143 | fast | timeout_partial |
| opt120_eval240_optimized_r1_v4 | 592 | 1 | - | - | 4500 | - | None | unknown | cancelled_budget |
| opt120_eval240_optimized_r2_v4 | 592 | 1 | - | - | 4500 | - | None | unknown | cancelled_budget |
| opt120_loop_2 | 592 | 1 | 3192.4 | 3224.4 | 3113.99 | 78.412 | 0 | fast | success |
| opt120_time_2 | 256 | 1 | 995.6 | 1056 | 248.492 | 747.108 | 0 | fast | success |
| opt120_time_3 | 592 | 1 | 342.2 | 475.2 | 342.704 | 0 | 0 | fast | success |

Total run node-hours: 9.902; budget: 8; within budget: False.

## 10. Reproduction

```bash
# Timing
PHASE=time PYTHON=python3 bash examples/suboff_shape_opt_L120.sh

# Gradient audit and loop
PHASE=audit PYTHON=python3 bash examples/suboff_shape_opt_L120.sh
PHASE=loop  PYTHON=python3 bash examples/suboff_shape_opt_L120.sh

# One evaluation case; repeat for both cases and both grids
PHASE=eval L=120 CASE=baseline  REPEAT=1 PYTHON=python3 bash examples/suboff_shape_opt_L120.sh
PHASE=eval L=120 CASE=optimized REPEAT=1 PYTHON=python3 bash examples/suboff_shape_opt_L120.sh
PHASE=eval L=120 CASE=baseline  REPEAT=2 PYTHON=python3 bash examples/suboff_shape_opt_L120.sh
PHASE=eval L=120 CASE=optimized REPEAT=2 PYTHON=python3 bash examples/suboff_shape_opt_L120.sh
PHASE=eval L=240 CASE=baseline  REPEAT=1 PYTHON=python3 bash examples/suboff_shape_opt_L120.sh
PHASE=eval L=240 CASE=optimized REPEAT=1 PYTHON=python3 bash examples/suboff_shape_opt_L120.sh
PHASE=eval L=240 CASE=baseline  REPEAT=2 PYTHON=python3 bash examples/suboff_shape_opt_L120.sh
PHASE=eval L=240 CASE=optimized REPEAT=2 PYTHON=python3 bash examples/suboff_shape_opt_L120.sh

# Aggregate and render tables
python3 tools/opt120_collect.py aggregate --out-dir docs/evidence/ad_opt120
python3 tools/opt120_collect.py tables --evidence-dir docs/evidence/ad_opt120
```

## 11. Completion status

| item | level | evidence |
|---|---|---|
| stability criterion and experiment plan | container-verified | `tools/opt120_collect.py`; synthetic stable-history smoke test |
| `L=120` timing | measured | `docs/evidence/ad_opt120/timing.json`; 256-core control: `timing_256.json` |
| gradient audit | measured | `docs/evidence/ad_opt120/audit.json` |
| `L=120` optimisation loop | measured | `docs/evidence/ad_opt120/loop.json` |
| `L=120` forward-only evaluation | measured | `docs/evidence/ad_opt120/eval_L120.json` |
| `L=240` re-check | partially measured / blocked | `docs/evidence/ad_opt120/eval_L240.json`; baseline fragments only, no optimised run |
| machine-time ledger | measured | `docs/evidence/ad_opt120/jobs.json`; over budget |
| independent review | not done | pending separate reviewer |

**Disposition: BLOCKED, pending independent review.**  The executor does not self-approve.  The completed `L=120` evidence is retained, but the requested two-grid conclusion is not claimed.
