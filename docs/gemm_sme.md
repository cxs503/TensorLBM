# [锚点=C3-LS-SME-GEMM] feat(gemm): add an SME-accelerated FP64 GEMM micro-kernel with runtime feature dispatch in the shared collision-GEMM module and benchmark it against the portable kernels

**HONEST-FAIL** — the SME FP64 kernel is real and equivalent (14/14 tests passed; maximum measured relative error 3.904e-15), but the FP64 L=240 P=16 fast-step A/B regressed from 4.571 s to 6.607 s per step (0.692x). The limiting factors are micro-kernel instruction/scheduling overhead and parallel tile granularity, not correctness.

## 1. Case and acceptance contract

The kernel computes row-major `C[M,N] = A[M,K] @ X[K,N]` in FP64. The collision cases use `M ∈ {19,27}`, `K=19`, and `N ∈ {4096,65536}`; general square cases use `1024³` and `2048³`. Equivalence is required against `torch.matmul` at relative max error `≤1e-12`. The performance decision threshold is `≥1.5x`; a negative result is acceptable only with a measured bottleneck attribution.

The application A/B is a periodic D3Q19 fast-step on the L=240 grid `[504, 504, 1440]` with `P=16` worker processes, FP64 state, 16 threads per worker, 256 requested cores, 2 warm-up steps and 40 measured steps. It uses the common collision matrices and the existing streaming primitive. It is not the full production SUBOFF geometry/boundary/force path.

## 2. Method

- Runtime evidence is read from `/proc/cpuinfo` and `getauxval` (through `os.getauxval` or libc). Dispatch requires arm64, SVE, SME and a 512-bit SVE vector length, giving an `8×8` FP64 ZA tile.
- The C kernel uses inline assembly only: `smstart`, `zero {za0.d}`, `ld1d`, `fmopa`, ZA horizontal-slice stores and `smstop`. A packed A panel makes each eight-row outer-product operand contiguous. OpenMP tasks own row-tile × column-band rectangles; row tails use a correctly strided scratch band and column tails use portable accumulation.
- The loader compiles on demand with the system compiler and hash-caches the shared library under `/tmp` by default. The remote jobs used a workspace cache override because the node `/tmp` was full; this does not change the repository default.
- `gemm_collision.py` dispatches CPU FP64 products only when `TENSORLBM_SME_F64_GEMM=1`; the default remains `torch.matmul`. `gemm_step.py` and existing test assertions were not modified.
- Microbenchmarks use the same job, inputs and preallocated output for the SME, portable, PyTorch-wheel and system-BLAS routes. Each row uses 2 warm-ups and 7 repeats; the table reports median GFLOPS and minimum-traffic bandwidth `8(MK+KN+MN)/median_s`.

## 3. Results

### 3.1 Equivalence

The remote suite reported `0` and `14 passed`. The maximum relative error over all timed microbenchmark routes was `3.904e-15`; the SME square-path errors were `2.6e-15` (`1024³`) and `3.9e-15` (`2048³`). The tests call the native kernel when available, so a deliberate kernel perturbation fails the equivalence assertions rather than silently exercising a fallback.

### 3.2 Microbenchmark GFLOPS

| M,K,N | threads | portable | torch wheel | SME | system BLAS |
|---|---:|---:|---:|---:|---:|
| 19,19,4096 | 1 | 6.56 | 9.27 | 5.69 | 5.09 |
| 19,19,65536 | 1 | 12.22 | 15.01 | 14.74 | 6.96 |
| 27,19,4096 | 1 | 7.30 | 10.85 | 8.35 | 5.80 |
| 27,19,65536 | 1 | 13.21 | 16.71 | 15.99 | 7.45 |
| 1024,1024,1024 | 1 | 34.39 | 34.41 | 15.74 | 11.33 |
| 2048,2048,2048 | 1 | 35.34 | 35.39 | 14.19 | 11.41 |
| 19,19,4096 | 8 | 32.10 | 47.02 | 13.93 | 13.67 |
| 19,19,65536 | 8 | 54.19 | 47.90 | 46.93 | 13.21 |
| 27,19,4096 | 8 | 39.85 | 65.03 | 41.37 | 17.65 |
| 27,19,65536 | 8 | 66.48 | 50.30 | 68.69 | 17.25 |
| 1024,1024,1024 | 8 | 168.13 | 167.83 | 76.78 | 70.64 |
| 2048,2048,2048 | 8 | 189.37 | 188.56 | 50.83 | 62.93 |
| 19,19,4096 | 256 | 6.30 | 0.21 | 7.09 | 3.97 |
| 19,19,65536 | 256 | 72.09 | 11.47 | 172.00 | 7.95 |
| 27,19,4096 | 256 | 14.09 | 1.07 | 32.38 | 6.76 |
| 27,19,65536 | 256 | 66.28 | 16.96 | 296.81 | 22.04 |
| 1024,1024,1024 | 256 | 328.41 | 264.52 | 208.30 | 158.04 |
| 2048,2048,2048 | 256 | 431.79 | 477.96 | 179.60 | 184.86 |

### 3.3 Minimum-traffic bandwidth (GB/s)

| M,K,N | threads | portable | torch wheel | SME | system BLAS |
|---|---:|---:|---:|---:|---:|
| 19,19,4096 | 1 | 2.77 | 3.91 | 2.40 | 2.15 |
| 19,19,65536 | 1 | 5.14 | 6.32 | 6.21 | 2.93 |
| 27,19,4096 | 1 | 2.63 | 3.90 | 3.00 | 2.09 |
| 27,19,65536 | 1 | 4.74 | 5.99 | 5.74 | 2.67 |
| 1024,1024,1024 | 1 | 0.40 | 0.40 | 0.18 | 0.13 |
| 2048,2048,2048 | 1 | 0.21 | 0.21 | 0.08 | 0.07 |
| 19,19,4096 | 8 | 13.55 | 19.84 | 5.88 | 5.77 |
| 19,19,65536 | 8 | 22.82 | 20.17 | 19.76 | 5.56 |
| 27,19,4096 | 8 | 14.33 | 23.39 | 14.88 | 6.35 |
| 27,19,65536 | 8 | 23.85 | 18.04 | 24.64 | 6.19 |
| 1024,1024,1024 | 8 | 1.97 | 1.97 | 0.90 | 0.83 |
| 2048,2048,2048 | 8 | 1.11 | 1.10 | 0.30 | 0.37 |
| 19,19,4096 | 256 | 2.66 | 0.09 | 2.99 | 1.68 |
| 19,19,65536 | 256 | 30.36 | 4.83 | 72.43 | 3.35 |
| 27,19,4096 | 256 | 5.07 | 0.38 | 11.65 | 2.43 |
| 27,19,65536 | 256 | 23.78 | 6.08 | 106.48 | 7.91 |
| 1024,1024,1024 | 256 | 3.85 | 3.10 | 2.44 | 1.85 |
| 2048,2048,2048 | 256 | 2.53 | 2.80 | 1.05 | 1.08 |

The best SME/portable microbenchmark ratio was `4.48x` for `(27, 19, 65536), 256 threads`. This does not meet the application-level decision rule by itself: the square path is slower than the portable/torch paths, and the small-`N` collision cases do not show a consistent win.

### 3.4 Application A/B

| route | max step time (s) | mean worker step time (s) | native calls | fallback calls | finite |
|---|---:|---:|---:|---:|---|
| off | 4.571 | 4.571 | 0 | 1344 | True |
| on | 6.607 | 6.607 | 1344 | 0 | True |

Speedup `off/on = 0.692x`; slowdown `on/off = 1.445x`. All 1,344 expected native calls were made in the enabled arm, so the regression is not a silent fallback.

## 4. Evidence and figures

Raw machine-readable evidence is in `docs/evidence/gemm_sme/equivalence.json`, `microbenchmark.json`, `application.json` and `ledger.json`. Committed evidence is JSON-only by repository policy; the API progress report carries the comparison plots separately.

## 5. Bottleneck, limitations and notes

- The kernel keeps only one ZA tile live per task and re-enters streaming mode per OpenMP task. It has no multi-tile register blocking, repacks A on every call, and pays a scratch-band copy for `M=4/19/27` tails. These costs dominate the square and small-`N` cases.
- The large-`N` collision microcases scale well at 256 threads, but the application uses 16 processes × 16 threads with different NUMA placement and tile granularity. The measured application regression shows that the microcase win does not transfer to the fast-step.
- The 256-thread microbenchmark is allocation-normalized. An earlier 592-thread run was discarded because it exceeded the 256-core allocation; it is retained only in the accounting ledger as discarded.
- The remote `/tmp` filesystem was full. Jobs used workspace cache/temp directories; the code default remains `/tmp`. No remote package installation was performed.
- The application is a periodic FP64 fast-step, not a production SUBOFF run. No physical drag/force accuracy claim is made.
- The C source is expected next to the Python loader. Packaging metadata was outside the allowed edit scope and was not changed.
- Independent review is pending; the executor does not self-approve.

## 6. Error judgment

| quantity | reference | measured | criterion | answer |
|---|---|---:|---|---|
| GEMM relative max error | torch FP64 matmul | 3.904e-15 | `≤1e-12` (and therefore `<3%`) | yes |
| application step time | SME disabled | 6.607 s vs 4.571 s | `≥1.5x` speedup | no; `0.692x` |
| physical force/drag | none in this task | n/a | not claimed | not applicable |

## 7. Machine-time ledger

| job | cores | waited (s) | wall (s) | rc | status | note |
|---|---:|---:|---:|---:|---|---|
| sme1_app_1 | 256 | 665.4 | 696.7 | 0 | passed | application A/B |
| sme1_bench_1 | 256 | 122.4 | 163.3 | 0 | discarded | thread count exceeded allocated cores; superseded |
| sme1_bench_2 | 256 | 151.1 | 178.8 | 0 | passed | microbenchmark |
| sme1_eq_1 | 16 | n/a | n/a | n/a | cancelled | precheck environment was not enabled |
| sme1_eq_10 | 16 | 62.1 | 99.9 | 2 | failed | assembler FP64 SME support |
| sme1_eq_11 | 16 | 32.1 | 69.0 | 2 | failed | assembler FP64 SME support |
| sme1_eq_12 | 16 | 62.0 | 96.0 | 139 | failed | row-tail scratch overflow |
| sme1_eq_13 | 16 | 62.3 | 102.0 | 1 | failed | row-tail source stride bug |
| sme1_eq_14 | 16 | 62.1 | 101.4 | 0 | passed | equivalence suite |
| sme1_eq_2 | 16 | 271.3 | 295.5 | 1 | failed | stage layout mismatch |
| sme1_eq_3 | 16 | 723.9 | 747.6 | 1 | failed | stage layout mismatch |
| sme1_eq_4 | 16 | 302.5 | 339.0 | 1 | failed | stage layout mismatch |
| sme1_eq_5 | 16 | n/a | n/a | n/a | blocked | tunnel unavailable |
| sme1_eq_6 | n/a | n/a | n/a | n/a | blocked | tunnel unavailable |
| sme1_eq_7 | 16 | 32.0 | 70.4 | 2 | failed | getauxval fallback required |
| sme1_eq_8 | 16 | 152.4 | 189.3 | 2 | failed | cache filesystem full |
| sme1_eq_9 | 16 | 62.2 | 100.0 | 2 | failed | compiler temporary filesystem full |
| sme1_probe_1 | 4 | 31.9 | 65.9 | 0 | passed | compiler capability probe |

Total single-node wall time: `0.921 node-hours` (queue `2795.7 s`, runtime `519.1 s`), below the `8 node-hours` budget.

## 8. Reproduction

```bash
TENSORLBM_SME_F64_GEMM=1 python -m pytest tests/test_sme_f64_gemm.py -q
TENSORLBM_SME_F64_GEMM=1 python benchmarks/sme_f64_gemm_benchmark.py \
  --mode micro --threads 1 8 256 --repeats 7 --warmup 2 --out micro.json
TENSORLBM_SME_F64_GEMM=1 python benchmarks/sme_f64_gemm_benchmark.py \
  --mode app --L 240 --P 16 --threads-app 16 --steps 40 --warmup 2 \
  --sme-state both --out app.json
```

Set `CC` and `CFLAGS` to the system compiler with SME FP64 support when the default compiler cannot assemble the instructions. No compiler or wheel path is stored in the repository.

## 9. Site-information self-check

Every added or modified file was scanned with the strict site gate; each result was `[]` (`docs/evidence/gemm_sme/site_gate.json`). Container validation was `61 passed, 8 skipped` across the new and existing GEMM suites; microbenchmark and 40-step application smoke tests passed; the portable C build passed. The final `git status --short | head` is recorded in the completion report.
