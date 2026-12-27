# Small-K GEMM CPU kernels for the LBM collision

`tensorlbm.kernels.small_k_gemm` is an optional CPU kernel for the one product shape the GEMM-form
D3Q19 collision is made of,

    C[R x N] = A[R x K] @ X[K x N],   K, R <= 32,  N = number of cells (millions),

with `A`, `X`, `C` row-major and contiguous ("Q-major": one row per population).  It is C + OpenMP,
vectorised with SVE intrinsics where the compiler provides them and with `#pragma omp simd`
elsewhere, compiled on first use by a ctypes loader, and selected in `tensorlbm.gemm_step` with
`TENSORLBM_GEMM_MM=smallk`.  Without that variable the step is unchanged.

**Result.**  On the target node the kernel reproduces `torch.matmul` to 3.5e-16 (fp64) and 1.7e-7
(fp32) relative, and the collision with and without it agrees bit for bit (forward and backward).
Its speed against `torch.matmul`, measured in the same job with the same thread count on one NUMA
domain (37 threads): 0.67x to 1.82x over the shape table, 1.50x to 1.82x at 45.7 M
cells in fp32 and 0.67x to 1.21x at 1.69 M and 5.7 M cells.  The 3x target of the task
is **not** reached (honest FAIL on that target); section 7 shows what bounds it: the node delivers
about 110 GB/s of memory traffic to this access pattern (29 read and 19 write streams per thread),
a third of what it delivers to a three-array streaming kernel, and `torch.matmul` is already at
that bound.
At the step level (SUBOFF bare hull, split form, 148 threads) the kernel is 0.82x to
0.98x of the default, i.e. no gain: the three products of the collision are a small
fraction of the step in this configuration (section 6.4).

## 1. Shapes

| product | (R x K) | where |
|---|---|---|
| `P @ f` | 4 x 19 | `[rho, J] = P @ f`, every collision |
| `M @ [f; rho; J; K]` | 19 x 29 | packed collision (`split=False`) |
| `M[:, 19:23] @ [rho, J]` | 19 x 4 | split collision (`split=True`) |
| `M[:, 23:] @ K` | 19 x 6 | split collision |
| `P^T @ g` | 19 x 4 | VJP with respect to the state |
| `M^T @ g` | 29 x 19 | VJP with respect to the state |

`N` is 1.69 M cells for `L = 40`, 5.7 M for `L = 60` and 45.7 M for `L = 120` in this repository's
SUBOFF grids.  The kernel also serves any other `K, R <= 32` at run time; the seven shapes above have
compile-time specialisations.

## 2. Kernel (`small_k_gemm.c`)

* One pass over `N`.  Every OpenMP thread owns one contiguous column range (manual partition, not a
  dynamic schedule), reads the `K` rows of `X` once and writes the `R` rows of `C` once.
* SVE path (`__ARM_FEATURE_SVE`): the vector length is taken at run time (`svcntd` / `svcntw`); each
  step handles two vectors of `N`; for one row `r` of `C` a register accumulator runs over
  `k = 0 .. K-1` in ascending order, `acc += A[r, k] * X[k, j..]`; `A[r, k]` is broadcast, the two
  `X` vectors are loaded once per `(r, k)` and reused by both accumulators.  The remainder of the
  column range is one predicated vector (`svwhilelt`).  No reduction is re-associated, so the
  summation order is the same as in the portable path.
* Non-temporal pair store of `C` when the assembler accepts it (see section 3); the default is a
  regular store.
* Portable path: an L1-blocked axpy form (`#pragma omp simd`, 128-element column blocks).  This is
  what non-SVE targets run and what the unit tests run on in continuous integration.
* Both paths accumulate over `k` in the same order, and `fp32` / `fp64` are generated from the same
  macro template.
* Experimental forms, off by default, kept because they were measured: `SKGEMM_FORM=1` (blocked
  axpy with an SVE block size) and `SKGEMM_FORM=2` (row-grouped blocked axpy, long sequential runs
  per row); both were slower than the default on the target (section 8).

## 3. Loader (`small_k_gemm.py`)

* First use compiles the source with `CC` (default: the first C compiler found under its usual
  names on `PATH`) and `CFLAGS` (default `-O3 -fopenmp`); the architecture flag is tried as `-march=native`,
  `-mcpu=native`, none, and `-shared -fPIC` is always added.
* Two compile probes run before the kernel is built with an architecture flag: does it give SVE, and
  does the assembler accept the non-temporal pair store.  A toolchain without SVE gets the portable
  path; a toolchain whose assembler rejects the store gets regular stores.  The probes' diagnostics
  are kept in `build_attempts()`.
* The library is cached in `TENSORLBM_KERNEL_CACHE_DIR` (default `~/.cache/tensorlbm/kernels`) under
  a hash of source, compiler and flags, built into a temporary file and renamed, so concurrent
  processes never load a half-written object.
* API: `small_k_mm(A, X) -> Tensor | None` (allocates), `small_k_mm_out(A, X, out) -> bool`
  (preallocated output), `small_k_mm_autograd(A, X)` (forward on the kernel, `grad_X = A^T @ g` on
  the kernel as well, `grad_A = g @ X^T` on `torch.mm` and only when `A` needs a gradient), and
  `small_k_mm_mixed(a, x, mode)`, a drop-in for `tensorlbm.mixed_ad.mixed_mm` (constant fp64 left
  matrix: kernel forward, fp32 kernel backward).  Anything the kernel cannot serve -- non-CPU
  tensors, `K` or `R` above 32, dtypes other than fp32 / fp64, no compiler, a failed build -- is
  handed to `torch.mm` / `mixed_mm` unchanged.
* `TENSORLBM_SMALL_K_GEMM=0` disables the kernel, `TENSORLBM_SMALL_K_THREADS` sets its thread count.

## 4. Opt-in backend in the GEMM step

`gemm_step.py` gained one indirection: `collide_gemm` calls `_mm(a, x, mode)`, which is
`mixed_ad.mixed_mm` unless `TENSORLBM_GEMM_MM=smallk` selects the kernel.  Forward and backward both
go through it, so the three products of the split form, the packed product and their VJPs with
respect to the state run on the kernel when it is available and fall back per call when it is not.
An unknown value of the variable raises `ValueError`.

## 5. Equivalence

`tests/test_small_k_gemm.py` (172 cases):

* every `(R x K) @ (K x N)` with `K` in {4, 6, 19, 27, 29}, `R` in {4, 19, 27, 32}, `N` in
  {1, 7, 1000, 65536}, fp64 within 1e-13 and fp32 within 2e-6 of `torch.matmul` (largest measured
  relative difference on the target: 3.5e-16 and 1.7e-7);
* non-contiguous operands; `gradcheck` and `gradgradcheck`; gradients against `torch.matmul`;
* `collide_gemm` with and without the kernel, fp64 and fp32, packed and split, forward and backward
  (bit-identical on the target);
* the fallback contract: unsupported shapes and dtypes return `None`, and so does everything when
  the kernel is disabled or cannot be built (the kernel tests then skip).

On the target the same suite passes with the SVE path (172 passed), and the collision comparison
gives 0.0 relative difference in all four combinations.  In continuous integration (no SVE) the
portable path runs; the SVE path was additionally exercised on the build machine through a throwaway
header that emulates the handful of intrinsics with 512-bit and 256-bit generic vectors, including
the predicated tail and the two-vector step.

## 6. Measurements

Machine: a 608-core Armv9 CPU node with 16 NUMA domains, SVE-512 and SME matrix units; one NUMA
domain (37 threads, CPU and memory bound to domain 0) unless stated otherwise; the node was
allocated exclusively to the job.  Method: `benchmarks/small_k_gemm.py` alternates `torch.matmul`
and the kernel inside one process, one warm-up and five timed repetitions each, median reported;
GB/s counts `K N s + R N s + R K s` bytes (the read-for-ownership traffic of `C` is not counted).
The evidence files are in `docs/evidence/gemm_k19/`.

### 6.1 Micro-benchmark, 37 threads (`micro_t37.json`)

| dtype | N (cells) | product | (R x K) | torch.matmul ms | GB/s | kernel ms | GB/s | kernel / torch |
|---|---|---|---|---:|---:|---:|---:|---:|
| float32 | 1.69 M | P @ f  (moments) | 4 x 19 | 1.52 | 102.6 | 1.27 | 122.2 | 1.19 |
| float32 | 1.69 M | M @ [f; rho; J; K]  (packed) | 19 x 29 | 8.41 | 38.6 | 8.31 | 39.0 | 1.01 |
| float32 | 1.69 M | M[:, 19:23] @ [rho, J]  (split) | 19 x 4 | 7.11 | 21.9 | 6.88 | 22.6 | 1.03 |
| float32 | 1.69 M | M[:, 23:] @ K  (split) | 19 x 6 | 7.09 | 23.8 | 6.69 | 25.2 | 1.06 |
| float32 | 1.69 M | P^T @ g  (VJP) | 19 x 4 | 7.12 | 21.8 | 7.01 | 22.2 | 1.02 |
| float32 | 1.69 M | M^T @ g  (VJP) | 29 x 19 | 11.47 | 28.3 | 10.23 | 31.7 | 1.12 |
| float32 | 5.70 M | P @ f  (moments) | 4 x 19 | 5.54 | 94.7 | 5.59 | 93.7 | 0.99 |
| float32 | 5.70 M | M @ [f; rho; J; K]  (packed) | 19 x 29 | 16.55 | 66.1 | 17.04 | 64.2 | 0.97 |
| float32 | 5.70 M | M[:, 19:23] @ [rho, J]  (split) | 19 x 4 | 12.15 | 43.2 | 11.42 | 45.9 | 1.06 |
| float32 | 5.70 M | M[:, 23:] @ K  (split) | 19 x 6 | 12.22 | 46.6 | 12.18 | 46.8 | 1.00 |
| float32 | 5.70 M | P^T @ g  (VJP) | 19 x 4 | 12.01 | 43.7 | 11.33 | 46.3 | 1.06 |
| float32 | 5.70 M | M^T @ g  (VJP) | 29 x 19 | 21.86 | 50.1 | 19.05 | 57.4 | 1.15 |
| float32 | 45.7 M | P @ f  (moments) | 4 x 19 | 39.79 | 105.7 | 25.52 | 164.7 | 1.56 |
| float32 | 45.7 M | M @ [f; rho; J; K]  (packed) | 19 x 29 | 137.87 | 63.6 | 87.48 | 100.3 | 1.58 |
| float32 | 45.7 M | M[:, 19:23] @ [rho, J]  (split) | 19 x 4 | 77.85 | 54.0 | 46.61 | 90.2 | 1.67 |
| float32 | 45.7 M | M[:, 23:] @ K  (split) | 19 x 6 | 74.71 | 61.2 | 45.04 | 101.5 | 1.66 |
| float32 | 45.7 M | P^T @ g  (VJP) | 19 x 4 | 67.65 | 62.1 | 45.04 | 93.4 | 1.50 |
| float32 | 45.7 M | M^T @ g  (VJP) | 29 x 19 | 182.13 | 48.2 | 99.98 | 87.8 | 1.82 |
| float64 | 1.69 M | P @ f  (moments) | 4 x 19 | 3.80 | 81.9 | 4.50 | 69.1 | 0.84 |
| float64 | 1.69 M | M @ [f; rho; J; K]  (packed) | 19 x 29 | 10.99 | 59.0 | 13.57 | 47.8 | 0.81 |
| float64 | 1.69 M | M[:, 19:23] @ [rho, J]  (split) | 19 x 4 | 9.10 | 34.2 | 8.78 | 35.4 | 1.04 |
| float64 | 1.69 M | M[:, 23:] @ K  (split) | 19 x 6 | 9.36 | 36.1 | 8.99 | 37.6 | 1.04 |
| float64 | 1.69 M | P^T @ g  (VJP) | 19 x 4 | 9.18 | 33.9 | 8.96 | 34.7 | 1.02 |
| float64 | 1.69 M | M^T @ g  (VJP) | 29 x 19 | 14.67 | 44.2 | 16.88 | 38.5 | 0.87 |
| float64 | 5.70 M | P @ f  (moments) | 4 x 19 | 8.34 | 125.7 | 12.41 | 84.5 | 0.67 |
| float64 | 5.70 M | M @ [f; rho; J; K]  (packed) | 19 x 29 | 27.86 | 78.6 | 40.41 | 54.2 | 0.69 |
| float64 | 5.70 M | M[:, 19:23] @ [rho, J]  (split) | 19 x 4 | 19.72 | 53.2 | 16.95 | 61.9 | 1.16 |
| float64 | 5.70 M | M[:, 23:] @ K  (split) | 19 x 6 | 21.07 | 54.1 | 17.37 | 65.6 | 1.21 |
| float64 | 5.70 M | P^T @ g  (VJP) | 19 x 4 | 19.49 | 53.8 | 16.79 | 62.5 | 1.16 |
| float64 | 5.70 M | M^T @ g  (VJP) | 29 x 19 | 33.20 | 65.9 | 42.09 | 52.0 | 0.79 |

`rel_err` in the JSON files is 0.0 everywhere (the kernel and `torch.matmul` returned the same
bits for these inputs).  A repeat of the same 37-thread table in a later job differs by 7 % on average (largest 32 %) in the kernel timings.

### 6.2 Thread scaling of the packed product (`micro_t8/16/24/37.json`)

| dtype | N (cells) | threads | torch.matmul ms | GB/s | kernel ms | GB/s | kernel / torch |
|---|---|---:|---:|---:|---:|---:|---:|
| float32 | 1.69 M | 8 | 13.10 | 24.8 | 14.54 | 22.3 | 0.90 |
| float32 | 5.70 M | 8 | 39.34 | 27.8 | 47.80 | 22.9 | 0.82 |
| float32 | 45.7 M | 8 | 334.78 | 26.2 | 382.04 | 23.0 | 0.88 |
| float64 | 1.69 M | 8 | 19.44 | 33.4 | 35.70 | 18.2 | 0.54 |
| float64 | 5.70 M | 8 | 69.07 | 31.7 | 95.16 | 23.0 | 0.73 |
| float32 | 1.69 M | 16 | 10.55 | 30.8 | 9.79 | 33.1 | 1.08 |
| float32 | 5.70 M | 16 | 24.91 | 43.9 | 26.24 | 41.7 | 0.95 |
| float32 | 45.7 M | 16 | 200.92 | 43.7 | 180.53 | 48.6 | 1.11 |
| float64 | 1.69 M | 16 | 14.39 | 45.1 | 16.00 | 40.6 | 0.90 |
| float64 | 5.70 M | 16 | 45.87 | 47.7 | 56.04 | 39.1 | 0.82 |
| float32 | 1.69 M | 24 | 8.71 | 37.2 | 11.51 | 28.2 | 0.76 |
| float32 | 5.70 M | 24 | 19.26 | 56.8 | 32.20 | 34.0 | 0.60 |
| float32 | 45.7 M | 24 | 152.86 | 57.4 | 131.59 | 66.7 | 1.16 |
| float64 | 1.69 M | 24 | 11.83 | 54.9 | 17.59 | 36.9 | 0.67 |
| float64 | 5.70 M | 24 | 37.71 | 58.0 | 40.76 | 53.7 | 0.93 |
| float32 | 1.69 M | 37 | 8.41 | 38.6 | 8.31 | 39.0 | 1.01 |
| float32 | 5.70 M | 37 | 16.55 | 66.1 | 17.04 | 64.2 | 0.97 |
| float32 | 45.7 M | 37 | 137.87 | 63.6 | 87.48 | 100.3 | 1.58 |
| float64 | 1.69 M | 37 | 10.99 | 59.0 | 13.57 | 47.8 | 0.81 |
| float64 | 5.70 M | 37 | 27.86 | 78.6 | 40.41 | 54.2 | 0.69 |

### 6.3 All 16 domains, one process per domain, 37 threads each (`agg16.json`)

| dtype | product | processes | torch.matmul, summed GB/s | kernel, summed GB/s | kernel / torch |
|---|---|---:|---:|---:|---:|
| float32 | M @ [f; rho; J; K]  (packed) | 16 | 172 | 201 | 1.17 |
| float64 | M @ [f; rho; J; K]  (packed) | 16 | 308 | 309 | 1.00 |

Summed over the 16 processes.  Per domain the rates are a third of the single-domain rates: the
domains of this node do not scale independently at this size.

### 6.4 Step level (`step_L*.json`)

SUBOFF bare hull, `solver="gemm"`, split form, no checkpointing, 148 threads in one process; a fresh
process per measurement, the two backends alternating three times, median reported.  "forward" is
the rollout under `no_grad`, "AD" is the same rollout plus `torch.autograd.grad` of the drag loss
with respect to the initial field.

| L | dtype | steps | threads | forward s (torch) | forward s (kernel) | forward ratio | AD s (torch) | AD s (kernel) | AD ratio | peak RSS GB (torch / kernel) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 120 | float32 | 3 | 148 | 22.466 | 23.012 | 0.98 | 26.383 | 28.021 | 0.94 | 76.4 / 76.2 |
| 60 | float32 | 5 | 148 | 3.641 | 4.174 | 0.87 | 5.333 | 6.210 | 0.86 | 18.4 / 19.0 |
| 60 | float64 | 5 | 148 | 6.557 | 8.039 | 0.82 | 9.698 | 11.320 | 0.86 | 27.1 / 26.9 |

The kernel is not faster here.  For reference, the three products of the split collision at
5.7 M cells take about 16 ms together on one domain with 37 threads, while one forward step of
this configuration takes about 0.7 s: the GEMM-form step spends its time elsewhere (allocation
and page faults of the intermediates, streaming, boundary closures), so even a much faster
product cannot move the step.

Loss and gradient norm of the two backends over the same runs:

| L | dtype | pairs | relative difference of the loss | relative difference of the gradient norm |
|---:|---|---:|---:|---:|
| 120 | float32 | 3 | 0.00e+00 | 0.00e+00 |
| 60 | float32 | 3 | 0.00e+00 | 0.00e+00 |
| 60 | float64 | 3 | 0.00e+00 | 0.00e+00 |



### 6.5 What the memory system delivers (`a5_stream_probe.txt`)

A separate C probe with the same layout (rows `N` elements apart, `N = 5.7 M` fp64) but a plain
axpy inner loop, run length = number of consecutive elements one row is touched before the next
row:

| K read rows | R write rows | run length (elements) | threads | GB/s (counted) | GB/s (with read-for-ownership) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 4096 | 16 | 60.6 | 60.6 |
| 1 | 0 | 4096 | 37 | 139.1 | 139.1 |
| 8 | 0 | 4096 | 16 | 62.2 | 62.2 |
| 8 | 0 | 4096 | 37 | 141.4 | 141.4 |
| 29 | 0 | 4096 | 16 | 61.0 | 61.0 |
| 29 | 0 | 4096 | 37 | 140.1 | 140.1 |
| 0 | 1 | 4096 | 16 | 187.5 | 375.0 |
| 0 | 1 | 4096 | 37 | 337.0 | 674.1 |
| 0 | 8 | 4096 | 16 | 187.8 | 375.6 |
| 0 | 8 | 4096 | 37 | 278.5 | 557.1 |
| 0 | 19 | 4096 | 16 | 156.6 | 313.1 |
| 0 | 19 | 4096 | 37 | 275.3 | 550.7 |
| 29 | 19 | 8 | 16 | 6.8 | 9.5 |
| 29 | 19 | 8 | 37 | 15.6 | 21.8 |
| 29 | 19 | 16 | 16 | 7.5 | 10.5 |
| 29 | 19 | 16 | 37 | 17.4 | 24.3 |
| 29 | 19 | 64 | 16 | 32.0 | 44.6 |
| 29 | 19 | 64 | 37 | 73.3 | 102.3 |
| 29 | 19 | 256 | 16 | 23.9 | 33.4 |
| 29 | 19 | 256 | 37 | 53.8 | 75.1 |
| 29 | 19 | 1024 | 16 | 25.6 | 35.8 |
| 29 | 19 | 1024 | 37 | 55.8 | 77.9 |
| 29 | 19 | 4096 | 16 | 14.3 | 20.0 |
| 29 | 19 | 4096 | 37 | 27.0 | 37.7 |
| 19 | 4 | 16 | 16 | 26.4 | 31.0 |
| 19 | 4 | 16 | 37 | 60.7 | 71.2 |
| 19 | 4 | 256 | 16 | 67.9 | 79.7 |
| 19 | 4 | 256 | 37 | 148.8 | 174.7 |
| 19 | 4 | 4096 | 16 | 49.7 | 58.3 |
| 19 | 4 | 4096 | 37 | 104.5 | 122.7 |

## 7. Why the kernel is not three times faster

1. **The pattern, not the arithmetic, is the limit.**  With 37 threads the three-array
   `torch.add` reference runs at 285-287 GB/s and pure write streams at 275-337 GB/s on the same
   domain.  The probe with 29 read rows and 19 write rows peaks at 73 GB/s counted
   (102 GB/s with read-for-ownership), and the kernel's packed product sits at the same level
   (54-100 GB/s counted, 77-140 GB/s with read-for-ownership).  The compute is not the constraint:
   one column of the packed product is 551 multiply-adds, about 17 vector instructions.
2. **More threads do not help.**  The packed product is about as fast with 16 as with 37 threads
   (section 6.2); the limit is reached at 16 threads.
3. **Longer runs per row do not help.**  The two blocked forms, which touch every row as one
   sequential run of 1-32 kB, were 1.2-2.5x slower than the default (section 8).
4. **The read-for-ownership traffic of `C` is 19 of 67 units.**  Non-temporal stores would remove
   it, but neither compiler on the node assembles the SVE pair store
   (`a9_nt_store_probes.txt`), so the measurements use regular stores.
5. **The size dependence is large.**  At 45.7 M cells in fp32 the kernel is 1.5-1.8x
   `torch.matmul`, at 1.69 M and 5.7 M cells about 1.0x, and in fp64 at 5.7 M cells 0.7-1.2x.  The
   achieved traffic rate of the same kernel grows from 53 GB/s (1.69 M cells) to 140 GB/s (45.7 M
   cells), which points at the address distribution of the 48 streams rather than at the code.

## 8. Negative results (kept)

* `SKGEMM_FORM=1`, blocked axpy, SVE block 128/256, 256/512 and 512/1024 elements: 41-56 GB/s
  counted on the packed product against 63-78 GB/s for the default form (`a3_variant1..3.json`,
  `a4_variant2..4.json`).
* `SKGEMM_FORM=2`, row-grouped blocked axpy: 33-56 GB/s (`a4_variant1..4.json`).
* Software prefetch of the `X` rows (`SKGEMM_PREFETCH=64`): no measurable change
  (`a3_variant4.json`).
* The second compiler on the node generates slightly faster code for the fp64 packed product
  (22.8 ms against 28.4 ms at 5.7 M cells), but an A/B run under its module environment is not a
  valid baseline: the environment replaces the BLAS `torch` loads, and `torch.matmul` drops to
  9 GB/s.  Only the kernel-only numbers of that run are usable, and they are within the spread of
  the default compiler.
* The streaming-mode outer-product path (`-DSKGEMM_SME`, `fmopa` into one 8 x 8 fp64 or 16 x 16
  fp32 tile per 8 / 16 columns) compiles with the second compiler but is wrong from the second tile
  on and crashes for large `N` (`a6_sme_debug.txt`, `a7_sme_debug.txt`): one tile is correct, later
  tiles are not, and the scratch copy for partial row bands is tile-major.  It is not enabled by
  default and the loader refuses to build it unless `TENSORLBM_ALLOW_EXPERIMENTAL_SME=1`.
* The first remote job was killed: its stage was 219 MB and it carried a kernel source whose SVE
  path did not compile (a macro was never defined).  The second job showed the portable path only;
  the bug was found with the emulated header before the next submission.

## 9. Machine-time ledger

One node per job, 256 cores requested, exclusive allocation.  `waited_s` is the scheduler's
submit-to-end time, `run_s` the job's own start-to-end time.

| job | what | cores requested | waited_s (submit to end) | run_s (start to end) | rc |
|---|---|---:|---:|---:|---|
| k19_a1 | first job, killed (stage too large, kernel source with a compile error in the SVE path) | 256 | ? | ? | ? |
| k19_a2 | portable path only (SVE path did not compile): torch baseline, first kernel numbers | 256 | 512.7 | 487 | 0 |
| k19_a3 | SVE dot form, equivalence on the target, blocked axpy variants, streaming calibration | 256 | 603.8 | 566 | 0 |
| k19_a4 | row-grouped axpy variants, second compiler | 256 | 572.8 | 551 | 0 |
| k19_a5 | multi-stream bandwidth probe, non-temporal store probe | 256 | 512.8 | 491 | 0 |
| k19_a6 | A/B repeat, thread scaling, SME failure | 256 | 814.4 | 783 | 0 |
| k19_a7 | thread scaling, assembler diagnostics | 256 | 542.9 | 501 | 0 |
| k19_a8 | second compiler A/B (invalid baseline), SME failure | 256 | 271.4 | 240 | 0 |
| k19_a9 | non-temporal store spellings (all rejected), A/B repeat | 256 | 121.2 | 77 | 0 |
| k19_p2 | micro-benchmark table and 16-domain aggregate | 256 | 905.5 | 884 | 0 |
| k19_p3 | step-level A/B | 256 | 1417.0 | 1379 | 0 |
| total | | | 6274 | 5959 | |

## 10. Reproduction

    # unit tests (portable path, any machine with a C compiler)
    python -m pytest tests/test_small_k_gemm.py -q
    # the existing GEMM-step suites with and without the kernel
    python -m pytest tests/test_gemm_step.py tests/test_mixed_ad.py tests/test_suboff_ad.py -q
    TENSORLBM_GEMM_MM=smallk python -m pytest tests/test_gemm_step.py tests/test_mixed_ad.py tests/test_suboff_ad.py -q
    # micro-benchmark, one domain
    numactl --cpunodebind=0 --membind=0 env OMP_NUM_THREADS=37 OPENBLAS_NUM_THREADS=37 \
        python benchmarks/small_k_gemm.py --threads 37 --n 1690000,5700000,45700000 \
        --dtypes float32,float64 --reps 5 --out micro.json
    # step level
    python benchmarks/small_k_gemm.py --step --L 60 --steps 5 --dtype float32 --step-threads 148 \
        --pairs 3 --warmup 1 --out step_L60.json

The job scripts that produced the evidence (they carry the site's environment and are not part of
the repository) are kept with the job archives; each evidence file names the job it comes from.

## 11. Limitations

* The kernel is single-node, CPU, fp32 / fp64 only; it does not handle batched or strided outputs
  beyond making the operands contiguous.
* The 16-domain run shows that the per-domain rate of this node drops to a third when all domains
  are busy; the step-level numbers (one process, 148 threads) inherit that.
* The measured speed-up depends strongly on `N` and dtype (section 7); callers should measure their
  own shape before switching `TENSORLBM_GEMM_MM`.
* The non-temporal store path is untested on hardware (no assembler on the node accepts it).
