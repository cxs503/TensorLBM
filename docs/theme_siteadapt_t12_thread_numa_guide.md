# Thread-scaling guide for the D3Q19 collision GEMM and step

Generic, site-free performance guidance for choosing a thread count when
running the D3Q19 BGK collision + periodic-streaming step (and the small
GEMMs it is built from) on a CPU-only runner.  The companion micro benchmark
is `benchmarks/theme_siteadapt_t12_thread_scale.py`; every number in this
guide is produced by that script, so the same table can be regenerated on any
machine by running it (see "How to reproduce").

## Why this matters

The LBM step is a mix of two very different workloads:

- **small GEMMs** in the collision shape `19 x 19 x N` (one matrix is tiny,
  the other is wide).  These are latency-bound: the useful work per call is
  small, so the cost is dominated by thread-pool dispatch and memory
  traffic, not by arithmetic.
- **the collision + stream step** on a whole grid (`19 x G x G x G`).  This
  is memory-bandwidth-bound: it walks the full distribution field, so the
  cost scales with how fast the cores can pull data from memory.

The two workloads have *different* optimal thread counts, and both suffer
when the process is allowed to use every core on the machine ("full-core
thread thrash"): the extra threads add dispatch and contention without
adding useful work, and the median time can be several times worse than the
best configuration.

## What the script measures

`benchmarks/theme_siteadapt_t12_thread_scale.py` runs, for each thread count
in `1, 2, 4, 8, 16, 24, 32, 64, 128` (capped at the number of cores the
current process is allowed to use):

- `torch.mm` on two FP64 tensors of shape `(19, 19) x (19, N)` for
  `N = 4096` and `N = 65536` (the two collision-GEMM widths used in
  production);
- one full D3Q19 BGK collision + periodic stream step on `8^3` and `32^3`
  grids.

Each thread count runs in its own subprocess that sets
`torch.set_num_threads` **exactly once** at startup and never changes it
(changing the thread count downward inside one process can leave the torch
thread pool in a state where the next large operation stalls).  The parent
collects the per-thread median wall time (7 repeats after 3 warmups by
default), picks the recommended thread count (lowest median) and computes
the **full-core penalty ratio** = median at the largest tested thread count /
median at the recommended count.

Output is a JSON report (schema
`tensorlbm.siteadapt.t12.thread_scale.v1`) with one row per thread count per
workload, plus the `recommended` block.  The machine is described only by its
instruction-set family (`arm64` / `x86-64` / `other`); no node name, account,
queue or path is recorded.

## How to reproduce

```sh
python3 benchmarks/theme_siteadapt_t12_thread_scale.py --out results.json
```

The default run takes a few minutes on a 128-core runner (about 45 s of wall
time in the container smoke run below).  For a faster check use
`--repeats 3 --warmup 1`; the recommendation heuristic is stable at that
repeat count.

## Reference table (one CPU runner, 128 allowed cores)

Measured on the container (instruction-set family reported as `other`,
128 cores in the affinity mask), `--repeats 7 --warmup 3`, seed
`20261229`.  Median wall time in ms; `rec` = recommended thread count,
`ratio` = full-core penalty ratio.

| workload | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 64 | 128 | rec | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GEMM 19x19x4096 | 0.571 | 0.301 | 0.208 | 0.175 | **0.160** | 0.188 | 0.176 | 0.276 | 1.969 | 16 | 12.3 |
| GEMM 19x19x65536 | 9.468 | 4.956 | 2.802 | 1.819 | 1.049 | 1.317 | 1.390 | **0.633** | 4.301 | 64 | 6.8 |
| step 8^3 (512 cells) | **2.868** | 2.924 | 2.996 | 2.932 | 2.914 | 3.316 | 2.996 | 2.989 | 3.294 | 1 | 1.15 |
| step 32^3 (32768 cells) | 47.782 | 29.268 | 25.585 | 22.376 | **15.432** | 25.546 | 21.215 | 21.471 | 56.897 | 16 | 3.7 |

## Guidance

1. **Do not default to "all cores".**  On this runner the full-core
   configuration is 3.7x to 12.3x slower than the best configuration for the
   same workload.  The extra threads are pure overhead for these
   latency/bandwidth-bound kernels.
2. **The optimal thread count is workload-dependent.**  The small collision
   GEMMs prefer a modest count (16 here; the 65536-wide GEMM prefers 64),
   while the tiny 8^3 step is essentially flat (1 thread is fine).  Pick the
   count with the lowest median for *your* dominant workload, not a
   one-size-fits-all value.
3. **Set the thread count once per process.**  The script's worker mode
   (`--worker <n>`) is the reference pattern: set
   `torch.set_num_threads(n)` at startup and never change it.  Avoid
   changing it downward mid-run.
4. **Bind threads to cores when the runner supports it.**  The existing
   compatibility-matrix readings (`docs/cpu_build_compat_matrix.md`) show
   that close binding (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`) plus a
   fixed thread count is the configuration that keeps the median stable
   across runs; the thread-scaling script here measures the *count* side of
   that pair.
5. **Regenerate the table on your own machine.**  The numbers above are from
   one runner and are meant as a shape of the problem, not as a universal
   constant.  Run the script on the target machine and use its
   `recommended` block.

## Caveats

- The step numbers include the periodic stream (gather/cat path in
  `src/tensorlbm/solver3d.py`); a different stream implementation or a
  non-periodic boundary will shift the absolute numbers but not the
  qualitative conclusion (small GEMMs are latency-bound, the step is
  bandwidth-bound).
- The script measures FP64.  Mixed-precision (bf16 forward / FP64
  accumulate) paths have their own error budget and are covered by the
  separate T07/T08 work; this guide is about thread count only.
- The full-core penalty ratio is computed against the *largest tested*
  thread count, which is the affinity cap of the current process; on a
  machine with a smaller cap the ratio will be smaller.
