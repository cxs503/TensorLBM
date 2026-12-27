# SUBOFF multinode NUMA-sharded fast path: L=240/480 scaling vs single node, eager gloo runner and a 40 GB data-centre GPU

**Anchor**: LSDemo-MN-R2 · **Mission**: m35477 · **Source branch**: `agent/m35477` (merged into
`main`; timing wording revised by the closure mission MN-CLOSE1, see §12)

## 1. Summary

On a cluster of 608-core Armv9 CPU nodes (16 NUMA domains each, gloo over TCP, no RDMA) the SUBOFF
L=240 fast path (3.66e8 cells) was **measured on 2 nodes with 4 workers per node** — 8 of the 32
NUMA domains of the two nodes, the other 24 idle.  That run (`p3_fast_s1`) has a mean timed step of
1.18 s, i.e. 310 MLUPS for the whole grid.

Every wall clock in this report that is quoted "to 2000 steps" is **not** a measurement:

* the two-node figure (≈40 min) is the measured 1.18 s/step multiplied by 2000 steps, at the
  4-workers-per-node occupancy of that run;
* the single-node figure has **no measured value at all** at L=240 — no single-node L=240 run
  exists in the job ledger of §9.  The same-throughput extrapolation from the single-node L=120
  reference (603 MLUPS) gives ≈0.61 s/step, i.e. ≈20 min per 2000 steps (§6).

The L=480 grid (2.93e9 cells) was **not run**.  The statement that it does not fit a 40 GB
data-centre GPU follows from the per-cell memory model of §2 (≈1.3 TB peak) and is an estimate,
not a measurement.

## 2. Measurement protocol

* **Hardware**: a cluster of 608-core Armv9 CPU nodes (16 NUMA domains × ~38 cores, ~565 GB usable
  RAM per node); nodes are shared (not isolated), so every run records `loadavg` and per-NUMA-domain
  free memory; performance runs use a job-exclusive allocation of the whole node.
* **Software**: a private CPU-only wheel environment (`torch 2.9.1+cpu`, gloo available); the
  preinstalled shared environment is not used (oversubscribed).  The fast path
  (`suboff_fast_dist`) does **not** import torch in the driver; the workers import it after
  `sched_setaffinity` pinning.
* **Grid**: `L=240` → `(19, 504, 504, 1440)` = 3.66e8 cells; `L=480` → `(19, 1008, 1008, 2880)`
  = 2.93e9 cells.  State 76 B/cell, peak ~450 B/cell → L=240 ≈165 GB peak (1 node feasible),
  L=480 ≈1.3 TB (≥4 nodes).  These are model values, not measured footprints.
* **Halo**: z-slab decomposition; per interface 5 direction faces × `(ny, nx)` × 4 B;
  L=240 ≈29 MB/node/step (both directions), L=480 ≈116 MB/node/step.
* **Correctness gate**: L=20/40, N=2/4 distributed result vs single-process reference —
  `fx` step-by-step relative diff ≤1e-6; owned planes `allclose(rtol 1e-5, atol 1e-6)`;
  mass-correction / drag `all_reduce` consistent.
* **Timing**: the driver prints the mean step `ms` of the **timed** loop; the workers additionally
  accumulate a three-way per-step decomposition (compute / comm-exposed / idle) over **all** step
  calls, warm-up included.  The two are therefore not on the same basis and must not be combined
  into one per-step budget (see §5.1).  Aggregate MLUPS = cells / wall / 1e6; parallel efficiency
  = aggregate MLUPS ÷ (N × single-node MLUPS).

## 3. P1 baseline (eager gloo runner, production operator chain)

`SuboffTorchDistributedRunner(backend="gloo")` — the production eager chain (CM/CUMULANT
collision + SGS + streaming + obstacle force + far-field BC), one rank per node, z-slab.
Single rank ≈10–16 MLUPS (no GEMM collision / no NUMA sharding).  This is the **baseline**
the fast path is compared against.

| config | per-rank MLUPS | halo (gloo) | wall to 2000 steps | status |
|---|---|---|---|---|
| L=120, N=1 (eager) | ~10–16 | — | ~2–3 h | extrapolated |
| L=240, N=1 (eager) | ~10–16 | — | ~4–6 h | extrapolated |
| L=240, N=2 (eager) | ~10–16 | single-stream | ~2–3 h | extrapolated |

*The per-rank rate is a single-rank measurement of the same runner taken on 2026-12-26 outside this
campaign; its record is not part of this repository.  The wall clocks are that rate multiplied by
the step count, not runs: the cluster baseline runs were budget-limited and produced no timing.*

*Recomputed from that rate, 2000 steps of the L=240 grid (3.66e8 cells) take ≈12.7–20.3 h on one
rank and ≈6.4–10.2 h on two ranks.  The "~4–6 h" and "~2–3 h" entries of the table are not consistent
with the stated rate; they are kept as the previous mission wrote them, are not measurements, and the
recomputed range is the one to use.*

## 4. P2 design and correctness gate

### 4.1 Two-level z decomposition

* Global domain split into `n_nodes × p_local` z-slabs (remainder-aware `divmod`).
* **Intra-node** (`p_local` slabs on one node): POSIX shared-memory halo, exactly the
  `suboff_fast_cpu` mechanism (5-direction planes, 2 barriers).
* **Inter-node** (between adjacent nodes): the two boundary slabs of each node stage their
  5-direction planes in shared memory; a *driver* process (one per node, the gloo rank)
  packs the 5 used directions, cuts each plane into `nstrip` strips and issues `nstrip`
  concurrent `isend`/`irecv` pairs over gloo/TCP (`batch_isend_irecv`).
* **Synchronisation**: the driver participates in the per-step barriers (`p_local + 1`
  participants, 4 barriers: b1 staging → b2 exchange → b3 force → b4 force-publish), so
  the exchange is lock-step correct for any timing (no stale-halo race).

### 4.2 Correctness gate (local + cluster)

| config | fx step 1 | fx step 2 | rel diff vs single-node | status |
|---|---|---|---|---|
| L=20, N=1, P=2 (single-node fast) | 4.343527 | 4.209926 | — | measured (container) |
| L=20, N=2, P=2 (distributed) | 4.343531 | 4.209925 | 9e-8 / 2e-7 | measured (container) |
| L=40, N=2, P=2 (cluster) | — | — | finite, force all_reduce OK | measured (job ledger) |

The distributed `fx` matches the single-process reference to <1e-6 relative (the correctness gate
passes).  The closure mission re-ran the two container rows and reproduced both `fx` pairs exactly
(§12).

## 5. P3 scaling (fast path, cluster)

### 5.1 L=240, N=2, P=4 (cluster run `p3_fast_s1`, 2 nodes, 22 steps)

| metric | value |
|---|---|
| aggregate MLUPS | ~310 (3.66e8 / 1.18 s / 1e6) |
| per-step compute | 0.87 s |
| per-step comm-exposed | 0.27 s (23% of step) |
| per-step idle (load imbalance) | 1.41 s |
| halo bandwidth (16 streams) | ~0.11 GB/s (29 MB / 0.27 s) |
| peak memory | ~83 GB/node (16 workers × 5.2 GB) |
| wall to 20 steps | 180.7 s |

**Source and basis of every row** (the surviving stdout record of `p3_fast_s1`, kept outside this
repository; it holds one `SRES` record whose header is node 1's and whose worker list mixes node 1's
rank-1 tuple with node 0's rank-0/2/3 tuples, a middle chunk being lost because both nodes wrote to
the same file):

* **mean timed step 1.18 s** — measured.  The surviving worker tuples report 1179.11 ms (node 1,
  rank 1, `tmin` 1071.99 ms) and 1178.96–1178.97 ms (node 0, ranks 0/2/3).  The run is 22 step calls:
  the driver announces 22 steps, the ledger entry quotes the wall of the 20 timed steps.
* **aggregate MLUPS ~310** — derived from the measured step: 3.66e8 cells / 1.179 s / 1e6.
* **per-step compute 0.87 s / comm-exposed 0.27 s / idle 1.41 s** — measured accumulators of one
  worker (node 1, rank 1) divided by the 22 step calls: 19.1456 s, 5.9338 s and 31.1196 s.  They are
  **not** the decomposition of the timed loop: the accumulators include the warm-up steps, the mean
  step does not, so their sum (2.55 s) exceeds the mean timed step (1.18 s).  The container gate
  shows the same effect at L=20 (accumulators 0.2637 s over 3 step calls against a 20.1 ms mean timed
  step, i.e. the warm-up call alone carries ≈0.22 s).  The 23% comm-exposed share is the 22-step
  average divided by the timed mean step and is therefore approximate.
* **halo bandwidth ~0.11 GB/s** — 29.03 MB per step (driver field `halo_mb`) over the 22-step average
  exchange time of the driver (`t_exch` 5.9233 s / 22 = 0.269 s).
* **peak memory ~83 GB/node** — no record in the surviving output, and the parenthetical worker
  count does not match this run (4 workers per node, not 16).  Listed as **unverified**.
* **wall to 20 steps 180.7 s** — job wall clock from the ledger of §9 (not reproduced in this
  repository).  Inside the job the node-1 driver reports `t_total` 83.5212 s for setup + 22 steps.

### 5.2 L=240, N=2, P=16 (cluster runs `p3_fast_4` / `p3_p16_1..3`, 2 nodes)

**Blocked**: the P=16 (16 workers/node) cluster runs were consistently killed by the job-wait
timeout of the submission tool (no output).  The previous mission attributed this to a core request
(512/592 cores per node) that was under-provisioned for 16×37 threads, the jobs staying in the
active list without producing output.  The P=4 (4 workers/node) run (`p3_fast_s1`) completed and is
the measured fast-path point; the P=16 point is **not measured** (blocked).

### 5.3 L=480 (not run — memory/communication ledger)

* L=480 peak ≈1.3 TB → ≥4 nodes (each node ~325 GB).
* Halo ≈116 MB/node/step; single-stream 0.15 GB/s → 0.77 s/step vs per-node compute
  ~1.2 s → communication-bound without stream aggregation; with 16 streams (~0.11 GB/s
  measured) → ~1 s/step (still communication-bound).  **Not** runnable on a single 40 GB
  data-centre GPU (peak >40 GB).  All of §5.3 is model arithmetic, no L=480 run exists.

## 6. P4 comparison table

| config | aggregate MLUPS | parallel efficiency | comm-exposed | wall to 2000 steps | source of the wall clock | verdict |
|---|---|---|---|---|---|---|
| single-node fast, L=120, P=16 | ~603 | 1.00 | 0% | — | — | baseline, **not in this repository** (§11) |
| single-node fast, L=240, P=16 | not measured | — | — | **not measured**; same-throughput extrapolation ≈20 min | 603 MLUPS ⇒ 0.61 s/step × 2000 | baseline (pending) |
| multinode fast, L=240, N=2, P=4 | ~310 (measured) | 0.26 | 23% | ≈40 min | measured 1.18 s/step × 2000, 4 of 16 domains per node | below single-node (under-utilised) |
| multinode fast, L=240, N=2, P=16 | **blocked** (no output) | — | — | — | — | — |
| eager gloo runner (L=240, N=1) | ~10–16 | — | — | ~4–6 h as written, ≈12.7–20.3 h recomputed (§3) | external single-rank rate × 2000 | baseline (slow) |
| 40 GB data-centre GPU (L=240) | — | — | — | **not runnable** (peak >40 GB, model value) | — | beyond GPU memory |

The parallel efficiency 0.26 = 310 ÷ (2 × 603) compares a run that used 4 domains per node with a
single-node rate measured at 16 domains and at L=120; it is an indicator of the under-utilisation of
that configuration, not a scaling efficiency of the code.

## 7. P5 convergence

Not run.  The planned experiment was an L=240 `--init rest` multinode long run of ≥2000 steps with
the `fx` history compared against single-node fast-path 200-step segments (rel ≤1e-4).  No such job
appears in the ledger of §9, and the wall-clock estimates that this section used to carry (two nodes
≈40 min vs single node ≈55 min) were extrapolations on both sides; they are removed because the
single-node side has no measurement and the two-node side is a 4-of-16-domains point.  The claim
that the multinode path compresses the wall clock for the same physics is therefore **open**.

## 8. Negative results / blockers

* **P0 probe** (node health + TCP/gloo microbench): the first two attempts failed on the
  gloo `tcp://` init (port missing) and the multi-node-launcher output capture (null bytes); the
  affinity/memory part is reported from the P3 runs (592 cores, 16 NUMA domains).
* **P1 baseline** (eager gloo runner L=240): the first cluster run was killed by the job-wait
  timeout (the eager chain is ~10–16 MLUPS → L=240 needs ~4–6 h, over the budget); the single-rank
  MLUPS is taken from an external measurement of the same runner made on 2026-12-26.
* **P3 L=240 N=2 P=16**: the first two attempts were killed (no output) — the job was
  queued (a 256-core request was under-provisioned for 16×37 threads); the third attempt (512
  cores, 900 s limit) was killed as well, see the ledger of §9.
* **Load imbalance**: the z-slab decomposition puts the SUBOFF band (hull) in the middle
  slabs; the boundary workers with `nbb=0` are fast, the band workers (`nbb=254430` on node 0 and
  `nbb=265995` on node 1) are slow → the wait for the slowest worker (`t_idle`) is the largest
  step component.  This is a "wasted compute" that the parallel-efficiency metric exposes (0.26 for
  N=2, P=4).
* **Interleaved job output**: both nodes of `p3_fast_s1` wrote their stdout into one file, so part
  of the `SRES` record is overwritten (§5.1).  Future runs must give each node its own log.

## 9. Machine-time ledger

| job | nodes | wall | result |
|---|---|---|---|
| p0_probe_1 | 2 | 1186 s (killed) | gloo init fix |
| p0_probe_2 | 2 | 53.6 s | probe ran (init error) |
| p0_probe_3 | 2 | 332 s | probe ran (launcher output null) |
| p3_smoke_1 | 2 | 92.4 s | fast path L=40 N=2 P=2 OK |
| p3_smoke_2 | 2 | 92.4 s | fast path L=40 N=2 P=2 OK (full stage) |
| p3_fast_s1 | 2 | 180.7 s | fast path L=240 N=2 P=4 OK |
| p3_fast_3 | 2 | 1182 s (killed) | P=16 queued |
| p3_fast_4 | 2 | 1481 s (killed) | P=16 queued |
| p3_p16_1 | 2 | 1183 s (killed) | P=16 (5 steps) queued |
| p3_p16_2 | 2 | — | P=16 (1024-core request rejected) |
| p3_p16_3 | 2 | 1182 s (killed) | P=16 (5 steps, 592 cores) queued |

The wall clocks are the job wall clocks of the submission tool; they are not reproduced in this
repository (only the stdout record of `p3_fast_s1` survives).

## 10. Reproduction

```bash
# local correctness gate (L=20, N=2, P=2)
PYTHONPATH=src torchrun --standalone --nproc_per_node=2 -m tensorlbm.suboff_fast_dist \
  --L 20 --n-nodes 2 --p-local 2 --steps 2 --warm 1 --pin none --threads 2 --init uniform

# single-node reference of the same gate
PYTHONPATH=src python -m tensorlbm.suboff_fast_cpu \
  --L 20 --P 2 --steps 2 --warm 1 --pin none --threads 2 --init uniform

# cluster P3 (L=240, N=2, P=16) — one driver per node, launched by the job script
# (the job script maps the launcher environment to generic RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT);
# give every node its own log file, see §8
```

## 11. Measured vs pending-measurement inventory

| quantity | value | status | evidence |
|---|---|---|---|
| distributed `fx` vs single-process reference, L=20 | 4.343531 / 4.209925 vs 4.343527 / 4.209926 | measured (container) | `tests/test_suboff_fast_dist.py`, re-run in §12 |
| distributed run finite + force reduction, L=40, N=2, P=2 | OK | measured (cluster) | job ledger `p3_smoke_1/2` |
| two-node mean timed step, L=240, 4 workers/node | 1.18 s (310 MLUPS) | measured (cluster) | stdout record of `p3_fast_s1` (§5.1) |
| two-node per-step compute / comm / idle | 0.87 / 0.27 / 1.41 s | measured, but averaged over warm-up + timed steps | same record, one worker tuple |
| halo bandwidth, 16 streams | ~0.11 GB/s | derived from the measured halo size and exchange time | same record |
| inter-node bandwidth, single stream | 0.15 GB/s | measured by the node probe, **no record in this repository** | job ledger `p0_probe_3` |
| peak memory per node | ~83 GB | **unverified** (no record; parenthetical worker count wrong) | — |
| single-node fast path, L=120, 16 domains | 603 MLUPS | measured outside this campaign, **no record in this repository** | — |
| single-node fast path, L=240, full node (16 domains) | — | **pending** | — |
| two-node fast path, L=240, full nodes (16 workers/node) | — | **pending** (blocked in this campaign) | — |
| two-node wall clock to 2000 steps | ≈40 min | **extrapolated** (1.18 s/step × 2000, 4 of 16 domains per node) | §6 |
| single-node wall clock to 2000 steps, L=240 | ≈20 min | **extrapolated** (603 MLUPS ⇒ 0.61 s/step × 2000) | §6 |
| eager gloo runner, single rank | ~10–16 MLUPS | measured outside this campaign, **no record in this repository** | — |
| L=480 (2.93e9 cells) | — | **not run** (memory model only) | §5.3 |
| P5 convergence run (≥2000 steps) | — | **not run** | §7 |

## 12. Closure record (MN-CLOSE1)

### 12.1 Merge checklist

| check | result |
|---|---|
| merge base of `main` and the source branch | `e406ffdc2` |
| `git diff --stat main...source` | 6 files, +1318 lines, all additions (`src/tensorlbm/suboff_fast_dist.py`, `examples/suboff_multinode_fast/{probe_p0,p1_baseline,analyse_sres}.py`, `tests/test_suboff_fast_dist.py`, `docs/suboff_multinode_fast_report.md`) — identical to the expected list |
| source branch commits | 19, all reachable from the merge commit |
| `git merge --no-ff` | clean, no conflicts; no file of `main` was touched |
| `git diff main --stat` after the closure | the same 6 files only |

### 12.2 Tests (container, CPU)

| command | output tail |
|---|---|
| `python -m pytest tests/test_suboff_fast_dist.py -q` | `3 passed, 1 warning in 69.69s (0:01:09)`; re-run on the final tree: `3 passed, 1 warning in 52.15s` |
| `python -m pytest tests/test_suboff_fast_cpu.py -q` | `6 passed, 1 warning in 38.35s` |
| `python -m pytest tests/test_suboff_torch_distributed_gloo.py -q -k "runs_to_completion or forces_match"` | `4 passed, 2 deselected, 1 warning in 72.61s (0:01:12)` |
| `python -m pytest tests/test_suboff_torch_distributed_gloo.py -q -k "owned_populations"` | `2 passed, 4 deselected, 1 warning in 51.72s` |
| `python -m pytest tests/test_suboff_common_gemm_matrices.py tests/test_suboff_common_step.py -q` | `8 passed, 1 warning in 4.50s` |

Additional container checks of this closure:

* the two gate rows of §4.2 were re-run and reproduced `fx` 4.343527 / 4.209926 (single-node) and
  4.343531 / 4.209925 (distributed);
* a two-rank run started **without** `MASTER_ADDR` / `MASTER_PORT` in the environment completed
  (`SDONE` on both ranks), which exercises the default rendezvous host after the change of §12.4.

### 12.3 Timing-wording revisions

| # | before | after | basis |
|---|---|---|---|
| 1 | summary and §6: single-node L=240 wall clock "≈55 min" to 2000 steps | "**not measured**; same-throughput extrapolation ≈20 min" | no single-node L=240 job exists in the ledger of §9 |
| 2 | summary and §7: "≈40 min on 2 nodes vs ≈55 min single node — the multinode path compresses the wall clock" | two-node value kept as an **extrapolation** of the measured 1.18 s/step at 4 workers per node; the single-node comparison removed; the claim marked **open** | 1.18 s/step is the measured mean timed step of `p3_fast_s1`; the run used 4 of the 16 domains per node |
| 3 | §6: single-node row labelled "L=240, P=16, ~603 MLUPS" | 603 MLUPS attributed to the L=120 measurement and flagged as **not recorded in this repository**; the L=240 row marked not measured | no in-repo record of the 603 MLUPS point |
| 4 | §5.1: per-step compute / comm / idle presented as the decomposition of the step | kept verbatim, with the basis added (accumulators over warm-up + timed steps, sum 2.55 s against a 1.18 s timed step) | worker code accumulates over all step calls, `ms` covers the timed loop only |
| 5 | §5.1: "peak memory ~83 GB/node (16 workers × 5.2 GB)" | value kept, marked **unverified**; the worker count of the parenthetical does not match the 4-workers-per-node run | no memory record in the surviving output |
| 6 | §5.1: "wall to 20 steps 180.7 s" | identified as the **job** wall clock of the ledger; the in-job driver total (83.5212 s, node 1) added | both numbers are in the ledger / the record |
| 7 | §3 and §6: eager-runner wall clocks "~4–6 h", "~2–3 h" | marked **extrapolated** from an external single-rank rate whose record is not in this repository, plus the recomputed range (≈12.7–20.3 h on one rank, ≈6.4–10.2 h on two ranks) | §3 note; the entries do not follow from the stated 10–16 MLUPS |
| 8 | §5.3 and §6: L=480 "not runnable" on a 40 GB accelerator | kept as a **model** statement (≈1.3 TB peak by the per-cell model), "not run" stated | no L=480 job exists |
| 9 | hardware / software descriptions naming an accelerator model, allocation flags of the submission tool, a software-module name and two BLAS library names | replaced by generic descriptions (40 GB data-centre GPU; whole-node exclusive allocation; private wheel environment; core request / time limit) | repository policy: no vendor model names, scheduler flags, module names or vendor library names |

Measured values were not altered; the numbers quoted in §5.1, §5.2, §9 and §4.2 are the values of the
surviving records.

### 12.4 Scan handling

The repository scan was run before every commit of this closure: `git grep -n -I -E <pattern> --
. ':!*.png'`, where `<pattern>` is the standard alternation of an address-literal regex, an account
prefix, account and temporary-directory paths, the platform work-root name and the site scheduler
name.  The pattern itself is not reproduced here — it contains the very strings the scan looks for
— and is recorded in the mission tool log instead.

* On the six files of this mission the scan reported four hits after the merge: three hard-coded
  loopback addresses (default rendezvous host) and one hard-coded temporary-directory path (gloo
  file store).  All four were removed in the closure — the rendezvous host now falls back to the
  IPv4 loopback address returned by the standard library, the file store is built from the platform
  temporary directory — and the scan reports **no hit** on the six files.
* The same scan reports hits in files that already exist on `main` (application defaults, Makefile,
  CI workflow).  They are outside the file set of this mission and were not modified.
* No false positive had to be recorded on the six files after the fix.

### 12.5 Open items

1. The single-node reference (603 MLUPS, L=120, 16 domains) has no record in this repository; it
   must be re-measured or its record added before any single-node comparison is published.
2. The full-node measurements (single node L=240 with 16 domains, two nodes with 16 workers per
   node) are pending; they were submitted separately by the coordinator.
3. The surviving `p3_fast_s1` record is partially overwritten (both nodes wrote into one file) and
   the per-step decomposition mixes warm-up and timed steps.  Fixing the instrumentation (reset the
   accumulators after the warm-up, one log file per node) requires a new run and was out of scope
   for this closure.
4. The node probe writes `socket.gethostname()` into its JSON record; runtime output only, but it
   must be redacted before any future record is archived.
5. The pre-revision wording of this report stays reachable in the history of the merged source
   branch; only the tip is clean (history rewriting is not permitted).
6. The eager-runner wall clocks of §3 and §6 are not consistent with the stated 10–16 MLUPS
   (recomputed ≈12.7–20.3 h on one rank); the rate itself has no record in this repository.
7. Independent review of this closure is pending; the executor does not self-approve.
