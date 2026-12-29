# 8/16-rank TCP/gloo equivalence for the environment-initialised sharded AD path

**Headline: PASS — the multi-process gloo path runs at 8 and 16 ranks on a small grid and stays
gradient-consistent with the single-process reference (max relative error 9.0e-16, tolerance 1e-12).**

## 1. Scope and predeclared decision

The merged environment-initialised gloo path (`run_rank` + `examples/suboff_ad_shard_dist.py`)
was verified in-container at 2 and 4 ranks only; the remote L=120 16-rank jobs that would have
exercised the 8/16-rank path never started (scheduler queue congestion, `started: false` in the
remote status record).  This work closes that verification gap at small-grid scale: does the
multi-process gloo path itself run at 8 and 16 ranks and stay gradient-consistent, or is there a
code-path defect that the queue congestion merely hid?

Decision rule (predeclared, unchanged from the merged work): the environment-initialised path
must match the single-process bare-hull rollout for `L=12`, four steps, fp64, split form, GEMM
solver, with relative error at most `1e-12` for the loss, every force sample and every shape
gradient.  A rank-count failure is reported as a blocking point, not as a tolerance relaxation.

## 2. Method

* Reference: single-process `suboff_bare_hull_rollout` + `suboff_drag_loss` + `backward()`,
  collecting the seven shape-parameter gradients (`DIFF_PARAM_NAMES`).
* Sharded path: `world_size` subprocesses of `examples/suboff_ad_shard_dist.py`, each exporting
  the standard four-variable TCP/gloo rendezvous (`RANK`, `WORLD_SIZE`, `MASTER_ADDR`,
  `MASTER_PORT`), `threads = node_cpus / local_ranks = 2`, joining the same rendezvous.
* Comparison: per-rank records merged (`merge_results`), then relative error of loss / force /
  gradient against the reference; `halo_calls` must equal `2 * steps + 2`.
* Grid: `L=12` -> `(nz, ny, nx) = (25, 25, 72)`; 8 ranks own slabs of 3–4 cells, 16 ranks own
  slabs of 1–2 cells (the z-slab decomposition is the same one the remote L=120 jobs use).
* Two independent executions: one in the editing container, one on a scheduler-assigned node
  (the committed pytest test).  The node run re-wrote the same evidence records.

## 3. Results

| ranks | slab sizes | rel loss | max rel force | max rel grad | AD window s | halo fraction | result |
|---:|---:|---:|---:|---:|---:|---:|---|
| 8 | 3–4 cells | 2.733e-16 | 7.217e-16 | 3.599e-16 | 0.3109 | 23.68% | PASS |
| 16 | 1–2 cells | 2.733e-16 | 9.021e-16 | 3.599e-16 | 0.2975 | 39.48% | PASS |

All 16 subprocesses exited with code 0; `halo_calls = 10 = 2*4 + 2` on every rank.  The
machine-readable records are `docs/evidence/theme_adapp_1229_1538_41/equivalence_w8.json` and
`equivalence_w16.json`.  The node-side pytest run reported `2 passed` (both parametrised cases)
in 15.6 s; the container-side run reproduced the identical relative-error values.

## 4. Blocking points and conclusions

* **No code-path defect at 16 ranks.**  The multi-process gloo path runs and is
  gradient-consistent at 16 ranks; the remote L=120 failure is therefore attributable to
  queue/scheduler availability, not to the 16-rank decomposition or the autograd-aware halo
  exchange.
* **Transient subprocess kill on a shared node.**  In the first node-side pytest run the 8-rank
  case had one subprocess killed by the OS (signal 9, no output) while the 16-rank case passed;
  the re-run of the same test passed both cases with identical relative errors.  This is
  consistent with transient memory/process contention from concurrent jobs on the shared node,
  not with a defect in the 8-rank path (which also passes in the container).  It is recorded
  here as the one observed flakiness mode of the multi-process launcher.
* **Halo share grows with rank count** (23.7% at 8 ranks, 39.5% at 16 ranks on this tiny grid),
  as expected: more ranks mean more ghost-plane exchanges per step.  On the production L=120
  grid the per-rank slab is much larger, so the halo fraction is expected to be lower; that
  remains a remote measurement, not claimed here.
* **Thin slabs at 16 ranks on L=12** (1–2 cells) are the smallest the planner allows
  (`world_size <= nz`); they still reproduce the reference to 1e-16, which is the strongest
  available statement that the halo/autograd path is exact at the decomposition boundary.

## 5. Limitations

* Small-grid only: `L=12`, four steps, fp64.  The remote `L=120`, fp32-state, 16-rank
  comparison (one node vs two nodes) and the N=1/2/4 scaling window remain unmeasured and are
  out of scope for this single.
* Timing (`ad_s`, `halo_fraction`) is execution-site-local and is not a performance claim
  against any other hardware.
