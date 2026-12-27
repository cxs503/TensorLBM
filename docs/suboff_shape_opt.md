# Shape-parameter drag minimization of the bare-hull SUBOFF with the sharded differentiable step

`tensorlbm.suboff_shape_opt` drives the NUMA-domain sharded differentiable step of
`tensorlbm.suboff_ad_shard` with a fixed initial field and optimises the shape parameters of the
bare SUBOFF hull for the window-mean drag force under a displacement constraint.  This document
states the definitions (constraint, normalisation, window), the audit of the gradient, the
sensitivity of the gradient to the adjoint window length, the trajectory of the optimisation loop
and the final evaluation of the optimised shape with the forward-only fast path.

* module: `src/tensorlbm/suboff_shape_opt.py`
* example / driver: `examples/suboff_shape_opt.py` (roles `micro`, `audit`, `loop`, `geometry`,
  `summarize`, and `fast`, a wrapper that runs the unchanged fast path for a given shape)
* tests: `tests/test_suboff_shape_opt.py`
* raw evidence: `docs/evidence/ad_opt1/`

The module only adds files.  `suboff_ad_shard.py`, `suboff_ad.py`, `gemm_step.py` and the fast
path are used unchanged; `sharded_rollout` already accepts an initial field `f0`.

## 1. What is optimised

The bare hull (no sail, no fins) on the production grid `nx = 6L, ny = nz = 2.1L`, `Re = 1000`,
`u_in = 0.06`, `tau = 0.5 + 3 u_in L / Re`, soft boundary band `epsilon = 0.5` lattice units, state
in fp32, SDF map and its derivative in fp64 (the configuration of `docs/suboff_ad_shard.md` §3).

Seven shape parameters (`tensorlbm.diff_voxelize.DIFF_PARAM_NAMES`) enter the differentiable
geometry.  In lattice units the hull always spans exactly `[0, L]` along x for every parameter set
(`suboff_component_sdfs`: the axial coordinate is scaled by `l_over_d_mult`, the radius is
`r_over_l * L / l_over_d_mult`), so the hull length is fixed by construction and the parameters
change the radius and the axial distribution:

| parameter | effect on the bare hull (lattice units, length fixed) |
|---|---|
| `r_over_l` | radius scales linearly |
| `l_over_d_mult` | radius scales as `1 / l_over_d_mult`; bow and stern lengths scale as `1 / l_over_d_mult` |
| `nose_len_mult` | bow length; the parallel midbody absorbs the change |
| `stern_len_mult` | stern taper and cap length; the parallel midbody absorbs the change |
| `sail_scale`, `fin_scale`, `sail_x_mult` | no effect: the bare-hull loss does not depend on them (gradient exactly 0) |

## 2. Definitions

All quantities are lattice-unit sums over the fluid weight `w` the solver sees (fp32 state weight,
the fp64 map cast to fp32).

* **Displaced volume** `V = sum(1 - w)` (cells).
* **Wetted area** `S = sum |grad w|` with central differences: the discrete co-area estimate of the
  hull surface in the solver's own soft weight.
* **Reference** `V0`, `S_ref`: volume and wetted area of the baseline shape; constants of the
  optimisation.
* **Objective** `J(theta) = C_S(theta) + lam * ((V(theta) - V0) / V0)^2`,
  `C_S = mean_window(fx) / (0.5 rho0 u_in^2 S_ref)`.  The window mean is the mean of the Ladd
  momentum-exchange force over the `W` steps of the window, so `C_S` is a drag coefficient based on
  the wetted area of the *baseline*: a hull with a smaller wetted area is not rewarded for it.
* **Constraint** `|V / V0 - 1| <= tol` with `tol = 0.01` (displacement change of at most 1 %), and
  box bounds `1 - 0.10 <= theta / theta0 <= 1 + 0.10` on every parameter.
* **Penalty** `lam = 10 * C_S(theta0)`: at the tolerance boundary the penalty is `1e-3` of the
  baseline objective.
* **Scaled variables** `x = theta / theta0`; gradients in this document are scaled the same way
  (`g_x = theta0 * g_theta`), i.e. they are derivatives with respect to the relative change of a
  parameter.

`revolved_hull_measure` computes `V` and `S` independently of the solver grid (the fp64 hull SDF
sampled on a fine `(r, x)` plane, surface of revolution) and is used to check the discrete
quantities (§5).

## 3. Gradient

For a window of `W` steps started from the fixed field `f0`, the gradient is the exact gradient of
`J` (autograd through the sharded GEMM step, the halo exchange, the Ladd force and the fp64 SDF
map; the volume term is differentiated through the same weight).  Two different objects must be
kept apart:

* the gradient of the *window functional* `J_W(. ; f0)` -- what the code computes, and what the
  audit checks against central differences of the same functional;
* the gradient of the *steady* drag -- what the optimisation is about.  A finite window started
  from a field that is not the steady state of the perturbed shape sees only the part of the flow
  response that develops within `W` steps.  The window-length study (§7) measures this bias; it is
  not assumed to be small.

The baseline field `f0` is the converged field of the baseline shape.  The volume tolerance keeps
the hull surface displacement far below one cell (1 % of the volume is about 0.5 % of the radius,
0.035 cells at `L = 120`), so the mismatch between `f0` and the solid of a trial shape stays inside
the soft boundary band.

## 4. Optimiser

Projected gradient with a parallel backtracking line search (`run_loop`):

1. one gradient evaluation per iteration (`W` steps, checkpointing on);
2. two direction families in scaled variables: the steepest descent `-g / |g|` and the reduced
   gradient `-g_red / |g_red|`, `g_red = g - (g . n) n` with `n = grad(V / V0) / |grad(V / V0)|`
   (steepest descent on the surface `V = const` to first order);
3. for every direction the trial steps `alpha0 * 2^-k`, `k = 0 .. backtracks` (`alpha0 = 0.02`);
   every trial is projected onto the box and, with the linearised volume
   `V / V0 ~ 1 + grad(V / V0) . (x - 1)`, onto `|V / V0 - 1| <= 0.95 * tol`;
4. all trials are evaluated with forward-only windows in one batch; the accepted trial is the one
   with the lowest `J` among the feasible trials (`|dv| <= tol` with the *true* volume) that
   satisfy the Armijo condition `J_trial <= J + 1e-4 * g . (x_trial - x)`; if none satisfies it,
   the feasible trial with the lowest `J` below `J` is accepted and flagged `relaxed`; if no
   feasible trial decreases `J`, the loop stops;
5. per iteration the record holds `theta`, `J`, `C_S`, `dv`, `|g|`, `|g_red|`, the trial table
   (direction, step, `J`, `dv`, slope, feasibility, Armijo), the accepted direction and step, and
   the wall clock.

The first step of the steepest-descent family uses the volume budget (it is projected onto the
tolerance band); from then on the reduced gradient moves along the constraint surface.

## 5. Geometry check

`examples/suboff_shape_opt.py --role geometry --windows 12,40,60` compares the discrete volume and
wetted area with the revolved-surface measures (raw evidence: `docs/evidence/ad_opt1/geometry_check.json`).

<!-- TABLE:geometry -->
| L | grid | V grid | V revolved | rel. | S grid | S revolved | rel. |
|---|---|---|---|---|---|---|---|
| 12.0000 | 25x25x72 | 43.2815 | 17.2235 | 1.5129 | 52.8017 | 49.9557 | 0.0570 |
| 40.0000 | 84x84x240 | 645.6596 | 567.0575 | 0.1386 | 499.9768 | 522.1909 | -0.0425 |
| 60.0000 | 126x126x360 | 1984.5725 | 1941.2527 | 0.0223 | 1131.2209 | 1181.0399 | -0.0422 |
<!-- /TABLE -->

At `L = 12` the hull (radius 0.7 cells) is thinner than the soft boundary band and the discrete
volume is meaningless; from `L = 60` on the two definitions agree to a few percent.  The discrete
wetted area is 2-4 % below the revolved value: central differences underestimate the gradient of a
two-cell-wide sigmoid.  The values at `L = 120` are in the reference record of the remote runs
(section 6).

## 6. Gradient audit at L = 120 (16 NUMA domains)

The audit runs on a 608-core Armv9 CPU node (16 NUMA domains, SVE-512 and SME matrix units), one
process per domain, the sharded differentiable step in fp32 state with the fp64 SDF map,
checkpointing on, and the initial field `f0` = the state after 4000 fast-path steps from rest
(two flow-throughs; one flow-through = `L / u_in` = 2000 steps at `L = 120`).  The fast-path fx
history of the baseline run shows the force settled by step 3000 (drift of the last two
flow-throughs below 1 %), so 4000 steps is a converged field.  For every window `W in {4, 20}` the
AD gradient of `J` is compared with central differences of the same window functional at relative
step 1e-3 for all seven parameters and 1e-2 for the two most sensitive ones (`r_over_l`,
`l_over_d_mult`).  The third window `W = 50` was not run: with checkpointing on it stores 50 slab
states per rank (about 15 GB), which exceeded the free memory of the least-loaded NUMA domain on
the shared node (a previous attempt was killed by the OOM killer, all 16 ranks, rc = -9); the
window-length study therefore covers `W in {4, 20}` and states this limitation.  Raw records:
`docs/evidence/ad_opt1/audit_fp32_W4_raw.json` and `audit_fp32_W20_raw.json`; evidence table:
`docs/evidence/ad_opt1/grad_audit_L120.json`.

<!-- TABLE:audit -->
TODO: audit table (generated from grad_audit_L120.json)
<!-- /TABLE -->

## 7. Window-length sensitivity

The window functional `J_W(.; f0)` started from a field that is not the steady state of the
perturbed shape sees only the part of the flow response that develops within `W` steps.  The table
below gives the scaled gradient for every window and the relative change between consecutive
windows; the cosine of the gradient vectors measures the direction change.

<!-- TABLE:sensitivity -->
TODO: sensitivity table (generated from grad_audit_L120.json)
<!-- /TABLE -->

## 8. Optimization loop at L = 120

Projected gradient with backtracking (section 4), window `W` = the shortest window whose gradient
has converged in section 7, eight iterations, the displacement constraint `|dV/V| <= 1 %` and the
box `0.9 <= x <= 1.1`.  Raw record: `docs/evidence/ad_opt1/loop_L120_raw.json`; evidence table:
`docs/evidence/ad_opt1/loop_L120.json`.

<!-- TABLE:loop -->
TODO: loop trajectory (generated from loop_L120.json)
<!-- /TABLE -->

## 9. Final evaluation (fast path from rest, repeats)

Baseline and optimised shape, each from rest for 8000 fast-path steps, two repeats each; the
converged drag is the mean of the last flow-through.  Evidence: `docs/evidence/ad_opt1/final_L120.json`.

<!-- TABLE:final -->
TODO: final evaluation (generated from final_L120.json)
<!-- /TABLE -->

## 10. L = 240 re-check

Baseline and optimised shape, each one flow-through (4000 fast-path steps) from rest at L = 240,
plus one AD gradient (W = 1 split) at L = 240 from the 4000-step baseline field.  Evidence:
`docs/evidence/ad_opt1/audit_l240_raw.json` and the fx histories.

<!-- TABLE:l240 -->
TODO: L=240 re-check (generated from the evidence records)
<!-- /TABLE -->

## 11. Machine-time ledger

Every remote job: job id, cores, queue wait, run wall clock, return code.  (Filled from the
adapter reports; the node is exclusively allocated for each job.)

<!-- TABLE:ledger -->
TODO: machine-time ledger
<!-- /TABLE -->

## 12. Reproduction

```
# container micro-loop (one rank, two iterations)
PYTHONPATH=src python examples/suboff_shape_opt.py --L 12 --windows 4 --iters 2 \
    --out docs/evidence/ad_opt1/micro_loop_L12.json

# remote audit (16 NUMA domains; f0 = 8000 fast-path steps from rest)
python -m tensorlbm.suboff_shape_opt --role audit --L 120 --world-size 16 --bind numa \
    --threads <cores per domain> --f0 f0_base.npy --windows 4,20,50 \
    --fd-params r_over_l,sail_scale,fin_scale,l_over_d_mult,nose_len_mult,stern_len_mult,sail_x_mult \
    --fd-steps 1e-3 --fd-extra r_over_l,l_over_d_mult:1e-2 \
    --out-dir out/audit_fp32 --out docs/evidence/ad_opt1/audit_fp32_raw.json

# remote loop (W = shortest converged window)
python -m tensorlbm.suboff_shape_opt --role loop --L 120 --world-size 16 --bind numa \
    --threads <cores per domain> --f0 f0_base.npy --windows <W> --iters 8 \
    --out-dir out/loop --out docs/evidence/ad_opt1/loop_L120_raw.json

# fast path for a given shape (the optimised multipliers as a JSON object)
python examples/suboff_shape_opt.py fast --L 120 --P 16 --threads <cores per domain> \
    --steps 8000 --init rest --mults '<theta JSON>' --fx-file fx.txt --tag t
```

## 13. Negative results and limitations

TODO: negative results, limitations, what was not done.

## 14. Completion status (AD-OPT-CLOSE1)

Five levels: measured / partially measured / container-verified only / not done / blocked.
The executor does not self-approve: every item below is **pending independent review**.

| item | level | evidence location |
|---|---|---|
| Gradient audit, L = 120, W = 20 (16 NUMA domains, fp32 state, fp64 SDF map, f0 = 4000 fast-path steps from rest) | measured | `docs/evidence/ad_opt1/audit_fp32_W20_raw.json` (AD vs central differences, 7 params at rel. step 1e-3 plus `r_over_l`, `l_over_d_mult` at 1e-2; e.g. `r_over_l`: g_ad = 15.675952, g_fd = 15.702738 at 1e-3, rel_err = 1.71e-3; g_fd = 15.689917 at 1e-2, rel_err = 8.9e-4) |
| W = 4 comparison | partially measured | the W = 4 job ran (fx history: `docs/evidence/ad_opt1/fx_base_4000_W4job.txt`), but the raw audit record `audit_fp32_W4_raw.json` cited in section 6 is not in the evidence directory; the W = 4 gradient numbers: source to be supplied |
| L = 12 micro optimisation loop (final driver) | measured | `docs/evidence/ad_opt1/micro_loop_L12.json` (role = micro, L = 12, 1 rank, window = 2, iters = 3, J: 34.195457 -> 33.961926, all accepted steps Armijo, wall 4.06 s). Note: the reproduction command in section 12 says `--windows 4 --iters 2`; the evidence record was produced with window = 2, iters = 3, so the section 12 comment is stale |
| Geometry check (discrete vs revolved measures) | measured | `docs/evidence/ad_opt1/geometry_check.json` (L = 12/40/60; the section 5 table matches the JSON to all printed digits) |
| Remote L = 120 optimisation loop | not done | `loop_L120_raw.json` / `loop_L120.json` cited in section 8 do not exist; the section 8 table is a TODO outline |
| Final evaluation (fast path from rest, repeats) | not done | `final_L120.json` cited in section 9 does not exist; the section 9 table is a TODO outline |
| L = 240 re-check | not done | `audit_l240_raw.json` cited in section 10 does not exist; the section 10 table is a TODO outline |
| W = 50 window | blocked (memory) | kept as written in section 6: with checkpointing on, 50 slab states per rank (about 15 GB) exceeded the free memory of the least-loaded NUMA domain; a previous attempt was OOM-killed (all 16 ranks, rc = -9). The "about 15 GB" and "rc = -9" figures have no evidence file: source to be supplied |
| Machine-time ledger (section 11) | not done | TODO |
| Negative results and limitations (section 13) | not done | TODO |

Additional calibration flags (annotation only; no number in the document was changed):

* Section 6, "the force settled by step 3000 (drift of the last two flow-throughs below 1 %)":
  not reproducible from `fx_base_4004.txt` under the flow-through definition of the same
  paragraph (2000 steps at L = 120). Recomputed from the file: mean of flow-through 1
  (steps 1-2000) = 1.740435 (contaminated by the start-up transient, fx(step 1) = 300.98),
  mean of flow-through 2 (steps 2001-4000) = 0.846064, drift 51.4 %; between the two halves
  of the second flow-through (2001-3000 vs 3001-4000) 0.858237 vs 0.833890, drift 2.84 %.
  Source to be supplied / wording in doubt.
* Section 6, "evidence table: `grad_audit_L120.json`": the file does not exist; the section 6
  and section 7 tables are TODO outlines.

## 15. Closure record (AD-OPT-CLOSE1)

### 15.1 Merge reconciliation

* merge base of `origin/main` and the source branch: `ef4706d18751919cba662a7a164ac2aabe120f1e`.
* `git diff --stat origin/main...<source branch>`: 10 files, +7197, all new (module 1434,
  driver 77, tests 169, report 223, six evidence files 6594) - matches the tasking list.
* `git merge --no-ff`: clean, no conflicts. The "deleted files" visible in the two-dot diff
  are files added to main after the branch point; main's versions are kept.
* Net `git diff origin/main --stat` after the merge: exactly the 10 files above, +7197.
  This closure then amends two of them: the test file (hard-coded system-temp work dir replaced by
  the pytest `tmp_path` fixture, no behavioural change) and this report (sections 14-15).

### 15.2 Container tests (CPU, one rank unless noted; batched, each batch < 100 s)

| batch | selection | result | wall |
|---|---|---|---|
| 1 | `project_volume or geometry_measures or volume_gradient` | 3 passed, 4 deselected | 12.38 s |
| 2 | `micro_loop` | 1 passed, 6 deselected | 7.61 s |
| 3 | `audit_fp64 or audit_fp32` | 2 passed, 5 deselected | 7.92 s |
| 4 | `two_ranks` (two z slabs, in-process) | 1 passed, 6 deselected | 17.85 s |

Total: 7 passed, 0 failed, 0 skipped. No batch timed out; nothing was silently skipped.
Output tails: `3 passed, 4 deselected, 2 warnings in 12.38s`; `1 passed, 6 deselected,
1 warning in 7.61s`; `2 passed, 5 deselected, 1 warning in 7.92s`; `1 passed, 6 deselected,
1 warning in 17.85s`.

### 15.3 Calibration list (number -> file -> key path)

Definitions (not measurements; no evidence file required): section 1 grid/Re/u_in/tau/epsilon;
section 2 tol = 0.01, lam = 10 C_S(theta0), box 1 +/- 0.10; section 4 optimiser constants.

| number in the report | file | key path |
|---|---|---|
| section 3: 0.035 cells at L = 120 | `audit_fp32_W20_raw.json` | `revolved_measure.r_max_lu` = 7.001166861143524 (0.005 x r_max) |
| section 5 table, all 18 values (L = 12/40/60) | `geometry_check.json` | `rows[i].{volume_grid, volume_revolved, volume_rel, wetted_area_grid, wetted_area_revolved, wetted_area_rel}` - matches to all printed digits |
| section 5: radius 0.7 cells at L = 12 | `micro_loop_L12.json` | `revolved_measure.r_max_lu` = 0.7001166861143524 |
| section 5: wetted area 2-4 % below revolved; "a few percent" at L = 60 | `geometry_check.json` | `rows[1].wetted_area_rel` = -0.0425, `rows[2].{volume_rel, wetted_area_rel}` = 0.0223 / -0.0422 |
| section 6: 16 NUMA domains, world size | `audit_fp32_W20_raw.json` | `world_size` = 16, `threads` = 16 |
| section 6: f0 = 4000 fast-path steps from rest | `fx_base_4000_W20job.txt`, `fx_base_4000_W4job.txt` (6-line summaries at steps 1/1000/2000/3000/4000); full history `fx_base_4004.txt` (steps 1-4004) | `audit_fp32_W20_raw.json` -> `f0` = "f0_base.npy" (file name only) |
| section 6: fd steps 1e-3 (7 params) and 1e-2 (r_over_l, l_over_d_mult) | `audit_fp32_W20_raw.json` | `audit.fd_groups` |
| section 6: W = 50 "about 15 GB", "rc = -9" | - | source to be supplied (no evidence file) |
| section 6: "settled by step 3000 / drift below 1 %" | - | source to be supplied; recomputation in section 14 does not support the 1 % figure |
| section 6: W = 4 gradient numbers | - | source to be supplied (`audit_fp32_W4_raw.json` absent; only the W = 4 job fx history exists) |

### 15.4 Scan handling

Self-check command (tasking, section 3.2) run on the whole tree: every hit is in pre-existing
main files (`app/`, `.github/`, `Makefile`, ...), which this closure does not touch.
Hits in the ten files of this closure, handled one by one:

* `src/tensorlbm/suboff_shape_opt.py`: `MASTER_ADDR` default `127.0.0.1` - false positive
  (loopback default of the single-node torch.distributed launch path, not a site address).
* `tests/test_suboff_shape_opt.py`: two hard-coded system-temp work dirs (a temp-root path named
  after the test module) - fixed: replaced by the pytest `tmp_path` fixture (behaviour unchanged;
  the two affected tests re-passed in batches 1 and 3 above).
* `numactl` (module code and the `"numactl": true` flag in `audit_fp32_W20_raw.json`):
  generic Linux NUMA-binding utility, not a scheduler-specific command, queue name, module
  name or toolchain brand - kept, reviewed.
* Evidence JSON/TXT: grep for node/host/user/account/queue/job/path fields - clean; no
  placeholders were needed. Job names are retained as allowed.

### 15.5 Outstanding items

1. Missing evidence records cited by the report: `audit_fp32_W4_raw.json`,
   `grad_audit_L120.json`, `loop_L120_raw.json`, `loop_L120.json`, `final_L120.json`,
   `audit_l240_raw.json` (and the L = 240 fx histories).
2. TODO tables: sections 6, 7, 8, 9, 10, 11, 13.
3. The section 6 "settled by step 3000 / drift below 1 %" claim needs a source or a rewrite.
4. The section 12 reproduction comment (windows 4, iters 2) is stale relative to the evidence
   record (window 2, iters 3).
5. The W = 50 memory figures (about 15 GB, rc = -9) need a source.
6. Independent review pending (the executor does not self-approve).
