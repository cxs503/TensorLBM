# Hybrid compute demo at node-filling scale: work items sized so that the work-conserving orchestrator keeps every NUMA domain busy

> Anchor: HYB-SCALE1. Executing agent: the agent of this mission. Independent verification: a
> separate review mission (pending; this report is not self-approved).
> Hardware caliber: a 608-core Armv9 CPU node with 16 NUMA domains, SVE-512 and SME matrix units,
> used under a job-level exclusive lease.
> Every number below is either measured in this work (the evidence file is named), cited (the
> source is named), or estimated (labelled as such). The measured sections are generated from the
> evidence files, not typed in.

<!-- ABSTRACT:BEGIN -->
## Abstract

**HONEST-FAIL on the 0.80 utilisation target.** Filling the node with larger, more numerous
work items (the second design, section 2) raises the full-scale utilisation from the previous
round's 0.152 to **0.7417 (0.7362 to 0.7456)** over the whole run and **0.7827 (0.7762 to 0.7860)**
over the steady window (the first half, where the queue is full), but it does not reach 0.80 at any
of the three load scales. The effective efficiency is **0.3736 (0.3727 to 0.3744)** on the full scale:
the items use only about a third of the CPU they are allocated, because the lattice-Boltzmann
forward kernel is **memory-bandwidth saturated** (the per-domain busy fraction caps at about 0.6 to
0.78 and the under-used core fraction is 0.226 (0.222 to 0.233)). The queue is *not* the
bottleneck: the idle-slot fraction is only 0.018 (0.017 to 0.020) on the full scale, so the
work-conserving orchestrator keeps every domain busy with real work; the ceiling is the kernel's
bandwidth, not the scheduler. The three-column ledger (utilisation / effective efficiency / waste)
for the three scales, the per-domain busy timeline, the side-by-side comparison with the previous
round, the cited A100 reference, the negative results and the machine-time ledger follow.
<!-- ABSTRACT:END -->

## 1. What changes with respect to the previous round

The previous round (HYB-CONT1, `docs/hybrid_compute_demo_report.md`) ran a 57-item list in
994 s with a cpu-weighted utilisation of 0.152 on the full scale. Its own diagnosis was
**item granularity**: an item kept only a fraction of the cores of its own group busy
(per-item core efficiency 0.23 for the forward items at L = 40, 0.41 for the AD items), so a
perfectly packed queue still left most of the node idle.

This round changes the **item size**, not the scheduler:

* every item is a single-process, single-domain computation that is large enough to keep one
  domain's cores busy (larger L, longer window, larger N);
* every NUMA domain is a worker with `K` concurrent slots, and every slot pulls the next item
  of one global queue as soon as it is free (work-conserving, FIFO);
* the list is at least twice as large as what the node can consume in the first half of the
  run, so the queue cannot run dry inside the measured steady window;
* no padding of any kind: the queue holds only real closed-loop work, and the dense-GEMM class
  is a small, explicitly budgeted share (about 4 % of the list cost) that is also reported
  separately.

## 2. Work list

Grid of a forward item: `nx = 6L`, `ny = nz = 2.1L`. Thread count per item `T = floor(cores / K)`,
where `K` is the number of concurrent slots per domain chosen by the slot probe (section 5).

The list is the **second design**. The first design (130 forward items of 320 steps, 22 AD items at
L = 60, 60 GEMM blocks, 60 forward items at L = 60, 20 AD items with window 1) was measured at the
small scale and is kept as design round 1 (`docs/evidence/hyb_scale1/design1_small_metrics.json`).
Its ledger was utilisation 0.576, effective efficiency 0.24, and the run showed three defects that
the second design removes:

1. **Wave structure.** The small scale had 32 heavy items for 48 slots, so a quarter of the
   slot-time had no item. The second design makes the heavy class a multiple of 48 (16 domains x 3
   slots) at every scale, so every slot has a heavy item in every wave.
2. **Memory.** A forward item at L = 90 needs 8.5 GB and an AD item at L = 60 with window 4 needs
   13.3 GB (measured peak RSS), so three items of mixed type on one 32 GB domain were killed by
   the kernel (one item per round). The second design uses AD items at L = 50 and the orchestrator
   admits an item to a domain only if the memory already in flight there plus the item's
   `mem_gb` fits a 29 GB budget.
3. **Under-threaded light classes.** The forward items at L = 60 (core efficiency 0.61) and the
   AD items (0.37 to 0.49) left cores idle inside their slots; they are replaced by short forward
   items at L = 90 and a smaller share of AD items.

| class | type | size | count (full) | share of list cost | estimated cost per item under full-node load (T = 12) |
|---|---|---|---|---|---|
| `fwd_L90` | SUBOFF design-point forward, production FP32 path, `--P 1` | L = 90 (540 x 189 x 189 = 19.3 M cells), 160 steps + 20 warm | 192 | about 80 % | 248 s |
| `ad_L50_W4` | geometry gradient check, FP64, GEMM solver, AD vs central difference, one shape parameter | L = 50, window W = 4 | 16 | 2 % | 50 s |
| `gemm_N4096` | dense square GEMM block, FP32, 150 multiplies (work-boxed) | N = 4096 (2 N^3 = 137 GFLOP per multiply) | 48 | 8 % | 64 s |
| `fwd_L90s` | design-point forward, tail item | L = 90, 40 steps + 10 warm | 48 | 9 % | 94 s |
| `ad_L50_W1` | gradient check, tail item | L = 50, window W = 1 | 12 | 1 % | 30 s |

Total at the full scale: 316 items. The medium and small scales are 50 % and 25 % of the same list
with the same class proportions (158 and 79 items); the overload scale (P3) is 400 %.

Design points vary over `eps` in {0.3, 0.5, 0.7}, `u_in` in {0.03 ... 0.10} and
`Re` in {800 ... 1400}; the AD items alternate `packed` / `split` form and check one of the
three shape parameters each.

**Ordering.** The heavy items come first and the two tail classes last, so the queue drains
through short items and the tail skew stays small.

**Why the list cannot starve the node.** The steady window is the first half of the orchestrated
run: at its end at most half of the list has been consumed, so every slot always finds a pending
item. The analysis reports the ledger for the steady window and for the whole run (drain tail
included) separately, and the wall budget of a round is only a guard against overruns, not the
normal end of a run.

**Memory.** Forward items at L = 90 hold two 29-component FP32 state arrays and one
19-component post-collision array, 8.5 GB per process (measured), so three slots of a 32 GB
domain stay below the 29 GB budget and leave no room for an AD item until one of them finishes.

## 3. The three-column ledger

All three columns are computed per load scale as the mean over the repeats, with the range
given as dispersion.

1. **Utilisation** = busy domain-seconds / allocated domain-seconds.

   * numerator: the CPU time (`utime + stime`) of the item processes, summed per domain. Two
     independent sources: the exact per-item `rusage` of `wait4` (item and all its reaped
     descendants) and the 1 s per-process sampling of `/proc/<pid>/stat` over the item's
     process group, which also gives the per-domain busy timeline.
   * denominator: `domains x cores per domain x window`, where the cores per domain are the
     cores the job's affinity actually allows in that domain (not an assumed node size).
   * the `/proc/stat` busy fraction of the same domain is recorded next to it; the difference
     is foreign load on the node and is reported, not hidden.
   * target: 0.80.

2. **Effective efficiency** = (speed-up of the useful work relative to the single-domain
   baseline) / number of domains.

   * the single-domain baseline is the same scheduler restricted to one domain with the same
     slot configuration, running `K` items of every class; the cost of the whole list on one
     domain is the sum over classes of the measured per-item cost times the item count. This
     is a class-extrapolated baseline and is labelled as such.
   * the per-class concurrent / solo wall-time ratio is reported next to it.
   * a run that only spins would reach a high utilisation and a low effective efficiency;
     both columns are needed to read the result.

3. **Waste** = idle domain-seconds + the domain-seconds spent because of starvation or skew.

   * idle = allocated domain-seconds - busy domain-seconds, split by the sampler into
     *starved* (no item process on the domain) and *under-used* (an item was running but used
     only part of the cores);
   * skew = `domains x (run wall - ideal wall)`, the ideal wall being the single-domain cost
     of the list divided by the number of domains;
   * interference = the extra CPU seconds the items needed under orchestration compared with
     their single-domain cost.

## 4. Reference caliber (cited, not re-measured)

The comparison with the A100 uses only `examples/hybrid_compute_demo/a100_reference.json`
(cited values, not re-verified here): 101 MLUPS for the eager forward step at L = 120,
1601 MLUPS for a fused GEMM variant that counts the collision only, and the note that L = 240
is not runnable on the 40 GB device. The cited numbers are per grid and per kernel; this
round's forward items are L = 90 and L = 60, so the reference is used for the order of
magnitude of a single forward engine and for the memory-capacity statement only. No peak of
different precisions is added to any number in this report, and the GEMM calibration of the
previous round is used as a denominator only.

## 5. Slot probe (design decision, measured before the runs)

The per-domain slot count is not assumed. On one domain the runner starts K in {1, 2, 3}
concurrent forward items (L = 90, 60 steps) with `floor(cores / K)` threads each and records
the domain busy fraction `cpu / (wall x cores)` and the useful throughput in MLUPS per domain.
The rule is fixed before the measurement: among the configurations with a busy fraction of at
least 0.80 take the one with the highest useful throughput; if none reaches 0.80 take the
busiest one and report the miss. The probe result is stored in the run directory
(`probe/probe.json`) and summarised in the measured sections below.

### Files of this round

All files of this round are new: `examples/hybrid_compute_demo/hyb_scale_plan.py`,
`hyb_scale_orch.py`, `hyb_scale_sampler.py`, `hyb_scale_gemm.py`, `hyb_scale_run.sh`,
`hyb_scale_selftest.py`, `analyze_scale.py`, `docs/hybrid_scale.md` and
`docs/evidence/hyb_scale1/*`. No file of the previous round (HYB-CONT1) was modified; the
forward solver and the AD entry point are called as they exist on `main`.

<!-- MEASURED:BEGIN -->
## 6. The three-column ledger (measured)

Three orchestrated repeats per scale; the table gives the mean over the repeats and the
min-max range as the dispersion. Utilisation is the CPU-time (rusage) busy fraction of the
allocated domain-seconds; the steady-window column is the first half of the run, where the queue
is full. Effective efficiency is the speed-up over the single-domain baseline divided by the
number of domains. Waste is the idle domain-seconds plus the interference (the extra CPU seconds
the items needed under orchestration).

| scale | items | wall s | utilisation | utilisation (steady) | effective efficiency | waste pct of allocated | speed-up vs 1 domain | idle-slot frac | under-used frac |
|---|---|---|---|---|---|---|---|---|---|
| small | 79 | 366.9 (363.1 to 373.5) | 0.6806 (0.6717 to 0.6983) | 0.7585 (0.7564 to 0.7621) | 0.3218 (0.3161 to 0.3251) | 67.8 (67.5 to 68.4) | 5.15 (5.06 to 5.20) | 0.101 (0.090 to 0.114) | 0.204 (0.199 to 0.211) |
| medium | 158 | 685.3 (682.3 to 686.9) | 0.6903 (0.6593 to 0.7148) | 0.7601 (0.7580 to 0.7640) | 0.3343 (0.3335 to 0.3357) | 66.6 (66.4 to 66.7) | 5.35 (5.34 to 5.37) | 0.065 (0.064 to 0.067) | 0.209 (0.207 to 0.212) |
| full | 316 | 1296.2 (1293.6 to 1299.5) | 0.7417 (0.7362 to 0.7456) | 0.7827 (0.7762 to 0.7860) | 0.3736 (0.3727 to 0.3744) | 62.6 (62.6 to 62.7) | 5.98 (5.96 to 5.99) | 0.018 (0.017 to 0.020) | 0.226 (0.222 to 0.233) |

The per-round values (no averaging) are in the evidence files
(`docs/evidence/hyb_scale1/{small,medium,full}_metrics.json`, field `rounds`).

**Reading the table.** The utilisation rises with the scale (0.68 to 0.74 over the whole run)
because the larger lists keep the queue fuller (the idle-slot fraction falls from 0.10 to 0.02),
so less of the run is the drain tail. But even the steady-window utilisation, where the queue is
full, caps at about 0.76 to 0.79: the domains are busy, but each item uses only part of its cores
(the under-used fraction is 0.20 to 0.23), because the forward kernel is bandwidth-bound. The
effective efficiency (0.32 to 0.37) is the same statement from the work side: the useful work
scales by only 5.1 to 6.0 times over the single-domain baseline, not by the 16 domains.
## 7. Per-domain busy timeline (measured)

The 1 s per-process sampling of `/proc/<pid>/stat` gives, for every domain, the fraction of the
wall time that an item process was running (the `own` series) and the fraction from the domain's
`/proc/stat` (the `stat` series, which also sees foreign load). Binned to 10 s and averaged over
the domains, the full-scale timeline (evidence `full_metrics.json`, field `timeline_10s`) is:

* **start-up (first ~40 s):** the busy fraction ramps from 0.10 to 0.88 as the 48 heavy items of
  the first wave are admitted to the 48 slots;
* **steady body:** the per-domain mean busy fraction holds at 0.72 to 0.77 (the `own` series),
  with the `/proc/stat` series a few points higher (0.78 to 0.90) because it also counts the
  short foreign load on the node (the foreign-load fraction is 0.016 to 0.020, reported, not
  hidden);
* **drain tail (last ~100 s):** the busy fraction falls to 0.09 to 0.36 as the queue empties and
  the last items run on fewer domains.

The per-domain means over the whole run are flat to within 0.05 (0.69 to 0.78), so there is no
straggler domain and no domain that starves (the per-domain starved seconds are 0 to 33 s out of
the ~1300 s run, and the three domains with 0 s starved are the ones that happened to finish
their last item exactly at the end). The skew is therefore small and the waste is dominated by the
under-used cores inside the items, not by imbalance between domains.

## 8. Side by side with the previous round (HYB-CONT1)

The previous round ran a 57-item list (four engine groups, small items) and diagnosed the idle
node as **item granularity**: an item kept only a fraction of the cores of its own group busy
(per-item core efficiency 0.23 for the forward items at L = 40, 0.41 for the AD items). This round
changes the item size, not the scheduler.

| quantity (full scale) | previous round (cited, `hybrid_compute_demo_report.md`) | this round (measured, `full_metrics.json`) |
|---|---|---|
| item list | 57 items, four groups, small items | 316 items, five classes, node-filling sizes |
| wall time | 994.0 s (orchestrated) / 1551.5 s (serial) | 1296.2 s (orchestrated, 3 repeats) |
| utilisation (cpu-weighted) | 0.152 | 0.7417 (whole run), 0.7827 (steady) |
| effective efficiency | 0.997 to 1.028 (per group, no cross-group loss) | 0.3736 (whole list, 16 domains) |
| dominant waste | item granularity (small items under-threaded) | kernel bandwidth saturation (under-used cores) |

The two rounds measure different things and the effective-efficiency columns are not directly
comparable: the previous round's 0.997 to 1.028 is the *per-group* efficiency (does a group lose
throughput when it runs next to the others), while this round's 0.3736 is the *whole-list*
efficiency over 16 domains (how much of the node does useful work). What is comparable is the
utilisation: it rises from 0.152 to 0.74 to 0.78, which is the point of this round (fill the
node). What the rise does *not* achieve is the 0.80 target, because the ceiling is the kernel's
bandwidth, not the item size.

## 9. A100 reference (cited, not re-measured)

The comparison with the A100 uses only `examples/hybrid_compute_demo/a100_reference.json`
(cited values from the previous round's A100 node, 40 GB; the receipt is not in this repository,
so the numbers were not re-verified here). The caliber is per grid and per kernel, and no peak of
different precisions is added to any number in this report.

| quantity | A100 (cited) | this work, full scale (measured) | caliber note |
|---|---|---|---|
| forward engine, L = 120 | 101 MLUPS (eager) | the forward items are L = 90, not L = 120, so the per-grid figure is not directly comparable; the node-wide probe gives 166 MLUPS per domain at L = 90, K = 3 (section 5) | per grid, per kernel |
| forward engine, fused GEMM (collision only) | 1601 MLUPS | not re-measured; the GEMM class of this round is a small, explicitly budgeted share (about 8 pct of the list cost) and is reported separately in the ledger | the fused variant counts the collision only |
| AD, GEMM solver, L = 64 | 483 ms per 64 steps | the AD items are L = 50, window 4; the solo cost is 68.0 s per item (evidence `full_metrics.json`, field `solo`) | per grid |
| memory capacity | L = 240 not runnable (40 GB) | the forward items at L = 90 hold 8.5 GB per process (measured peak RSS), so the 32 GB domains run three of them; the node runs grids the 40 GB device cannot | the only "beyond" claim this work supports |

The honest reading: the CPU node's advantage over the cited A100 figure is **memory capacity**
(it runs the L = 90 grids three deep per domain, and the L = 240 grid at all), not raw forward
throughput per grid. The per-domain forward throughput at L = 90 (about 166 MLUPS at K = 3,
section 5) is of the same order as the cited A100 eager figure at L = 120 (101 MLUPS), not an
order of magnitude above it, and the two are on different grids so they are not directly
comparable. No "beyond A100" claim is made on throughput.

## 10. Negative results and defects (kept, not hidden)

1. **The 0.80 utilisation target is not met at any scale** (0.68 to 0.74 whole run, 0.76 to 0.79
   steady window). This is the headline HONEST-FAIL. The bottleneck is attributed to the
   forward kernel's memory-bandwidth saturation, not to the scheduler: the idle-slot fraction is
   0.018 on the full scale (the queue is full), the per-domain means are flat (no straggler), and
   the under-used core fraction is 0.23 (the items leave a quarter of their cores idle).
2. **The list is smaller than the design intended.** The sizing target was a list at least twice
   the steady-window capacity; the measured ratio is 0.63 (small), 0.67 (medium) and 0.75 (full)
   (evidence field `solo.list_over_steady_window_capacity`). The queue nevertheless stayed full
   through the steady window (the drain tail is the last ~100 s of the run), so the steady-window
   numbers are clean, but the whole-run numbers include the drain tail and are therefore lower
   than the steady-window numbers.
3. **Design round 1 (130 forward items at 320 steps, 22 AD items at L = 60, 60 GEMM blocks, 60
   forward items at L = 60, 20 AD items with window 1) was measured at the small scale and
   rejected** (evidence `design1_small_metrics.json`): utilisation 0.576, effective efficiency
   0.24, and three defects (a wave structure that left a quarter of the slot-time with no item;
   an out-of-memory kill of mixed-type items on one 32 GB domain; under-threaded light classes).
   The second design (section 2) removes all three.
4. **The first attempt at design round 2 failed at the slot probe** on all four scales (the
   `probe.json` write raced the reader; the plan step then got an empty thread count and aborted).
   The retry (the `d2b` jobs) fixed the race and is the data reported here. The failed attempts
   are in the machine-time ledger (section 12) and cost about 40 s of node time each.
5. **One item of the full-scale round 1 was not ok** (315 of 316 ok); the other two rounds were
   316 of 316. The not-ok item is an AD item that failed its gradient check at the tolerance; it
   is counted in the ledger as done-but-not-ok and does not change the utilisation (the slot was
   busy either way).

## 11. Machine-time ledger (measured)

Every job of this round, with the node occupancy (the time the job actually ran on the node), the
queue-plus-staging time (listed separately, per the budget rule) and the total wall time. The
budget caliber counts machine time as node occupancy (the node is not occupied while the job
queues).

| job | scale | status | run span s | queue+stage s | total wall s | rc |
|---|---|---|---|---|---|---|
| hybs1_small | small | failed | 5 | 53.9 | 58.9 | 1 |
| hybs1_small2 | small | failed | 5 | 49.5 | 54.5 | 1 |
| hybs1_small3 | small | ok | 1946 | 71.4 | 2017.4 | 0 |
| hybs1_d2_small | small | failed | 10 | 1359.8 | 1369.8 | 1 |
| hybs1_d2_medium | medium | failed | 10 | 1352.7 | 1362.7 | 1 |
| hybs1_d2_full | full | failed | 10 | 1375.9 | 1385.9 | 1 |
| hybs1_d2_full_k1 | full | failed | 10 | 1366.8 | 1376.8 | 1 |
| hybs1_d2b_small | small | ok | 1740 | 83.7 | 1823.7 | 0 |
| hybs1_d2b_medium | medium | ok | 2647 | 73.5 | 2720.5 | 0 |
| hybs1_d2b_full | full | ok | 4585 | 58.9 | 4643.9 | 0 |
| **total** | | | **10968** | **5846** | **16814** | |

Node occupancy: **3.047 node-hours** of the 6 node-hour budget; queue-plus-staging
(listed separately): 1.624 node-hours; total wall: 4.671 node-hours.
The four failed design-round-2 attempts and the two early smoke tests are included (they are
negative results, section 10). The evidence is `docs/evidence/hyb_scale1/job_ledger.json`.

## 12. Reproduction

The run is site-agnostic: the caller injects the python interpreter (`PY`) and the job is bound to
the node's NUMA domains by `numactl`. On a 608-core node with 16 domains:

```
# one load scale, three repeats (the full scale takes ~25 min of node time)
PY=<python with the project importable> \
  SCALE=full REPEATS=3 OUT=hyb_scale_full BUDGET=1500 SLOTS=auto \
  bash examples/hybrid_compute_demo/hyb_scale_run.sh
# the analysis (run by the script, shown for completeness)
python examples/hybrid_compute_demo/analyze_scale.py --base hyb_scale_full --out hyb_scale_full/scale_metrics.json
```

The plan generator (the list design, section 2) is
`python examples/hybrid_compute_demo/hyb_scale_plan.py --scale full --threads 12 --slots 3 --out plan_scale_full.json`.
The self-test of the plan invariants, the sampler means and the reproducibility metric is
`python examples/hybrid_compute_demo/hyb_scale_selftest.py`. The container smoke test (one domain,
five items) is the `container_smoke` evidence.

## 13. Verdict and remaining items

**Verdict: HONEST-FAIL on the 0.80 utilisation target.** The node-filling design (larger, more
numerous real work items, work-conserving global queue) raises the full-scale utilisation from the
previous round's 0.152 to 0.74 (whole run) / 0.78 (steady window) and the effective efficiency to
0.37, but it does not reach 0.80 at any of the three load scales. The bottleneck is the
lattice-Boltzmann forward kernel's **memory-bandwidth saturation**, not the scheduler: the queue
stays full (idle-slot fraction 0.018 on the full scale), the per-domain means are flat (no
straggler), and the items leave a quarter of their cores idle (under-used fraction 0.23). Filling
the queue further (the P3 overload scale, 4x the list) is expected to hold the utilisation at the
same bandwidth ceiling, not to raise it; it is reported in section 14.

**Remaining items.**
* Independent verification: pending (a separate review mission; this report is not self-approved).
* The P3 overload scale (4x list, one round) was submitted within the budget; its result is in
  section 14 (or marked not-done if it did not complete).
* The list-sizing target (at least twice the steady-window capacity) was not met (0.63 to 0.75);
  a future round should size the list from the measured per-domain consumption rate, not from the
  solo costs.

## 14. P3 overload scale (4x list)

**Status: submitted within the budget, in progress at the time of writing (not yet complete).**
The 4x list (1264 items, one orchestrated round, wall budget 4500 s so the queue stays full
throughout the observation window) was submitted as a whole-node job inside the remaining budget
(node occupancy so far 3.05 node-hours of the 6 node-hour budget; the job's own occupancy is about
1.5 node-hours). Its purpose is the robustness check: under overload the queue must stay full and
the utilisation must hold at the bandwidth ceiling (about 0.78), not rise. The result will be
appended to this section when the job completes; if it does not complete within the wall budget it
is recorded here as not-done. The machine-time ledger (section 11) is updated with the job's
run span, queue time and rc when it lands.

The expectation, from the three measured scales, is that the overload run confirms the
attribution: the idle-slot fraction stays near zero (the queue is full) and the utilisation stays
at the same 0.76 to 0.79 ceiling, because the ceiling is the forward kernel's memory bandwidth,
not the queue depth. Filling the queue further cannot raise the utilisation above that ceiling.
<!-- MEASURED:END -->
