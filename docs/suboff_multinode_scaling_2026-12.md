# SUBOFF multi-node strong-scaling ladder (1/2/4/8 nodes), L=240 P=16, time to 2000 steps

**Anchor**: C3-LS-MN-SCALE2 · **Mission**: m35917 · **Date**: 2026-12-29

## Headline

`HONEST-FAIL — ` the full 1/2/4(/8)-node ladder was **not** completed in this campaign: the only
new cluster submission (the 1-node rung, `mnsc2_1n`) failed at launch (the 16-ranks-per-node launcher pattern
cannot be scheduled on a 1-node allocation, `required count: 16, total count: 1`), and the 4- and
8-node rungs were not run before the work was closed.  The ladder below therefore combines the two
points already measured in the repo (the 2-node **slow-batch** point of MN-R3, 2000 steps, and the
1-node **fast-batch** single-node reference of MN-R3) with the failed 1-node attempt; the 4- and
8-node rungs are marked *not obtained*.

## 1. Case

Production SUBOFF bare-hull case on the fast path (`tensorlbm.suboff_fast_dist`, full-node mode):
`L=240` → grid `(19, 504, 504, 1440)` = 3.66e8 cells, `P=16` (one process per NUMA domain, 37
threads each), `--init rest`, z-slab decomposition, intra-node POSIX shared-memory halo, inter-node
gloo over TCP (no RDMA).  The cluster is 608-core Armv9 CPU nodes (16 NUMA domains, ~565 GB usable
RAM); nodes are **not** isolated, so every run records the node memory batch (see §4).

## 2. What was done

* **P0 (container)**: wrote the generic, site-free ladder launcher
  (`examples/suboff_multinode_ladder.sh`) and the rung analyser
  (`examples/suboff_multinode_fast/analyse_ladder.py`).  The launcher self-detects the node memory
  batch from `MemTotal` (≥560 GB → `slow`, else `fast`), probes every node's `MemTotal` through the
  caller-supplied launcher, launches the rung through `launch_fullnode.sh`, captures the solver
  stdout through a read-only per-line timestamp filter (so the per-step wall of the timed loop can
  be recovered without touching the physics), and stamps the batch fields into the rank-0 SRES
  record.  Container smoke: `L=12` world_size=1 and world_size=2 (gloo) runs reproduce the
  single-rank `fx` to ~5e-7; the timestamp filter and the steady-state (first-10-steps-dropped)
  per-step recovery were validated on the container runs.
* **P1 (cluster)**: submitted the 1-node rung (`mnsc2_1n`, 1 node × 592 cores, 300 GB).  The
  per-node probe ran and recorded a **fast-batch** node (`memtotal_gb=501`); the rung itself failed
  at scheduler-launcher scheduling (see §5).  The 2/4/8-node rungs were not submitted (the loop was flagged
  before they could be).
* **P2**: assembled the partial ladder from the two MN-R3 points already in the repo plus the failed
  attempt (§3).  No number in this report is hand-copied: every value is read from the cited
  evidence JSON.

## 3. Ladder (partial)

| rung | batch | step time (ms) | 2000-step wall | parallel efficiency | source | status |
|---|---|---|---|---|---|---|
| 1 node, P=16 | fast | 244.847 (mean; min 217.609) | ≈489.7 s (≈8.2 min) | 1.00 (reference) | `rung_1n_fast_mnr3a4.json` (MN-R3 `mnr3a_4`) | carried over, **not re-run** |
| 2 nodes, P=16 | slow | 384.83 (max rank; 2000 steps) | ≈769.7 s (≈12.8 min) | 0.816 (vs slow-batch 1-node 628.251 ms) | `rung_2n_slow_mnr3a17.json` (MN-R3 `mnr3a_17`) | carried over, **not re-run** |
| 4 nodes, P=16 | — | not obtained | not obtained | not obtained | — | **not run** |
| 8 nodes, P=16 | — | not obtained | not obtained | not obtained | — | **not run** |

The two carried-over points are from **different batches** (fast 1-node vs slow 2-node), so they
cannot be combined into a single scaling efficiency; the only same-batch efficiency available is the
2-node slow-batch point (0.816 vs the slow-batch 1-node reference 628.251 ms).  The 2000-step wall
of the 1-node fast-batch row is the reference step time × 2000 (an extrapolation, not a 2000-step
run); the 2-node row is a measured 2000-step run.

## 4. Batch self-detection

The launcher records the node memory batch in the SRES `batch` field (rule: `MemTotal` ≥ 560 GB →
`slow`, else `fast`; the two known batches are ≈592 GB slow and ≈525 GB fast).  The `mnsc2_1n`
probe recorded `memtotal_gb=501` → `fast`.  Per the task rule, a job that lands on the slow batch is
recorded as-is (never re-pinned to the fast batch); only fast-batch results count toward the
fast-batch target.

## 5. Failure and fix (1-node rung)

* **Symptom**: `mnsc2_1n` (1 node × 592 cores) — the per-node probe succeeded, but the rung failed
  with a scheduler scheduling error (fail to schedule resource: required count 16, total count 1) (`sys_exit 10001`, rc 255).  No SRES was
  produced.
* **Diagnosis**: the rung used the 16-ranks-per-node launcher pattern (16 ranks per node), which is only
  schedulable on the full multi-node allocation used by MN-R3; on the 1-node allocation the scheduler could not place 16 ranks.
* **Fix (implemented, not cluster-validated)**: the ladder launcher was reworked to one-rank-per-node with the outer part of `launch_fullnode.sh` spawning the `p_local`
  NUMA-domain processes on each node (the scheduler sees one rank per node).  This matches the
  recipe's recommended pattern.  It was **not** re-submitted before the work was closed, so it is
  unvalidated on the cluster.

## 6. Machine-time ledger

| job | nodes | waited_s | wall_s | rc | node-hours | result |
|---|---|---|---|---|---|---|
| `mnsc2_1n` (this campaign) | 1 | 62.2 | 113.4 | 255 | 0.0315 | failed at scheduler-launcher scheduling (no measurement) |
| `mnr3a_17` (MN-R3, carried over) | 2 | 935.4 | 968.7 | 0 | 0.5382 | 2-node slow-batch, 2000 steps |
| `mnr3a_4` (MN-R3, carried over) | 2 (probe) | 61.1 | 88.9 | 255 | 0.0494 | fast-batch 1-node reference |

This campaign's own cluster usage: 0.0315 node-hours (well within the 8 node-hour budget).

## 7. Completion level (per item)

* 1-node rung: **failed** (attempted, no measurement; fix implemented but unvalidated).
* 2-node rung: **carried over** from MN-R3 (measured, 2000 steps, slow batch); not re-run.
* 4-node rung: **not run**.
* 8-node rung: **not run**.
* Ladder launcher + analyser: **container-validated** (smoke + timestamp/steady-state recovery);
  cluster path **unvalidated** (the one cluster submission failed at launch).
* A/B improvement (halo/collision overlap): **not done** (no capacity after the launch failure).

## 8. Open items

* Re-submit the 1-node rung with the reworked one-rank-per-node launcher (cluster validation).
* Run the 4-node (priority) and 8-node rungs to complete the ladder.
* Re-run the 2-node rung in the **fast** batch (the carried-over point is slow-batch) so the ladder
  is on a single batch.
* A/B the `--overlap` arm (halo/collision overlap) once a multi-node rung is running.

*Independent review pending (the executor does not self-approve).*
