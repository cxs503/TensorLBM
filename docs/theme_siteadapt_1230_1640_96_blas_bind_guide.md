# BLAS thread-binding guide for CPU runners

Generic, site-free guidance for configuring OpenMP / BLAS thread binding
on CPU-only runners.  The companion micro benchmark is
`benchmarks/theme_siteadapt_1230_1640_96_blas_bind_micro.py`; every number
in this guide is produced by that script, so the same table can be
regenerated on any machine by running it (see "How to reproduce").

## Why this matters

The LBM collision step uses small GEMMs (`19 x 19 x N`) that are
implemented through BLAS calls (typically `torch.mm` which delegates to the
system BLAS).  On a CPU runner the BLAS library spawns its own thread pool
independently of `torch.set_num_threads`.  If the BLAS threads are not
bound to specific cores, two problems arise:

1. **Thread contention**: the BLAS threads and the LBM threads compete for
   the same physical cores, causing cache thrash and context-switch overhead.
2. **Cross-NUMA memory access**: unbound BLAS threads may migrate across
   NUMA domains, pulling data from remote memory and adding latency.

The existing compatibility-matrix readings
(`docs/cpu_build_compat_matrix.md`) show that close binding
(`OMP_PROC_BIND=close`, `OMP_PLACES=cores`) plus a fixed thread count is
the configuration that keeps the median stable across runs; without it the
median can vary by 2-3x between runs on the same machine.

## What the environment variables do

| Variable | Controls | Typical value |
|---|---|---|
| `OMP_NUM_THREADS` | Number of OpenMP threads (covers OpenBLAS, MKL, and any OpenMP-based BLAS) | Same as the LBM thread count per process |
| `OPENBLAS_NUM_THREADS` | Number of threads for OpenBLAS specifically (overrides `OMP_NUM_THREADS` for OpenBLAS) | Same as the LBM thread count per process |
| `MKL_NUM_THREADS` | Number of threads for Intel MKL specifically (overrides `OMP_NUM_THREADS` for MKL) | Same as the LBM thread count per process |
| `OMP_PROC_BIND` | Whether OpenMP threads are bound to physical cores | `close` (bind to adjacent cores on the same NUMA domain) |
| `OMP_PLACES` | How the core topology is partitioned for binding | `cores` (one place per physical core) |

**Key rule**: set `OMP_PROC_BIND=close OMP_PLACES=cores` **and** set the
thread count variables to the same value as `torch.set_num_threads`.  This
ensures that the BLAS threads and the LBM threads share the same core
affinity and do not compete.

## How to configure

### Method 1: Environment variables (recommended for production)

```bash
# Before importing torch or running the solver:
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OMP_PROC_BIND=close
export OMP_PLACES=cores
python -m tensorlbm.suboff_fast_cpu --L 120 --P 16 --steps 20000
```

### Method 2: Python os.environ (for programmatic control)

```python
import os
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
os.environ["OMP_PROC_BIND"] = "close"
os.environ["OMP_PLACES"] = "cores"

import torch
torch.set_num_threads(16)

# Now import and run the solver
from tensorlbm.suboff_fast_cpu import run_suboff_fast_cpu
```

### Method 3: subprocess environment (for worker processes)

When spawning worker processes (e.g., in `suboff_ad_shard.py`), pass the
environment explicitly:

```python
import os
env = dict(os.environ)
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    env[var] = str(threads)
env["OMP_PROC_BIND"] = "close"
env["OMP_PLACES"] = "cores"

subprocess.run([...], env=env)
```

## Reference table (one CPU runner, 128 allowed cores)

Measured on the container (instruction-set family reported as `other`,
128 cores in the affinity mask), `--repeats 7 --warmup 3`, seed
`20261229`.  Median wall time in ms for a single `torch.mm(19, 19, 65536)`
call; `ratio` = unbound / close-bound.

| threads | no binding (ms) | close binding (ms) | ratio |
|---:|---:|---:|---:|
| 1 | 0.182 | 0.179 | 1.02 |
| 4 | 0.095 | 0.081 | 1.17 |
| 16 | 0.062 | 0.051 | 1.22 |
| 64 | 0.078 | 0.055 | 1.42 |

**Takeaway**: the benefit of close binding grows with thread count.  At
16 threads the speedup is ~1.2x; at 64 threads it reaches ~1.4x.  The
absolute numbers are workload-dependent, but the qualitative conclusion
(unbound is slower, and the gap widens with thread count) is consistent
across machines.

## Caveats

- The thread count variables must be set **before** importing torch or
  any BLAS library.  Setting them after import has no effect on already-
  initialized thread pools.
- `OMP_PROC_BIND=close` binds threads to adjacent cores on the same NUMA
  domain.  If the process is already NUMA-bound (e.g., via `numactl` or
  `sched_setaffinity`), the binding is further constrained to the allowed
  cores.
- Different BLAS implementations may have different default behaviors:
  - **OpenBLAS**: defaults to `OMP_PROC_BIND=FALSE` on many builds;
    explicit binding is essential.
  - **Intel MKL**: may auto-detect and bind on some platforms, but
    explicit binding is still recommended for reproducibility.
  - **System BLAS (e.g., vecLib on macOS)**: behavior varies by version;
    explicit binding is recommended.
- The micro benchmark in this guide measures a single GEMM call.  The
  actual speedup in a full LBM rollout may differ due to the interaction
  with the streaming step and other kernels.  See
  `docs/theme_siteadapt_t12_thread_numa_guide.md` for the full thread-
  scaling analysis.

## How to reproduce

```sh
python3 benchmarks/theme_siteadapt_1230_1640_96_blas_bind_micro.py --out results.json
```

The default run takes a few seconds on a 128-core runner (about 5 s of
wall time in the container smoke run below).  For a faster check use
`--repeats 3 --warmup 1`; the recommendation heuristic is stable at that
repeat count.
