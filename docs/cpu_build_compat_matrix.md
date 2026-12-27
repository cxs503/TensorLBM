# CPU build compatibility matrix: autodiff, common GEMM and SUBOFF fast-path tests

Hardware: a 608-core Armv9 CPU node with 16 NUMA domains. Two PyTorch builds were compared on the same node, each pinned to one
NUMA domain: **the upstream wheel build** (official CPU wheel, bundled generic BLAS) and
**the vendor-optimized BLAS build** (same PyTorch release, vendor BLAS). All numbers below are
read from the JSON evidence in `docs/evidence/cpu_compat_audit/` by
`docs/evidence/cpu_compat_audit/render_doc.py.txt`.

## 1. Builds and run configuration

Build B is the upstream wheel build and build C the vendor-optimized BLAS build; the evidence files use the
labels `upstream_wheel` and `vendor_blas` (`matrix_<label>.json`).

| item | upstream wheel build | vendor-optimized BLAS build |
|---|---|---|
| torch version | 2.9.1+cpu | 2.9.1a0 |
| python | 3.12.7 | 3.11.6 |
| threads per process (tests / ledger) | 37 | 24 |
| binding | none (NUMA domain only) | OMP_PROC_BIND=close, OMP_PLACES=cores |
| NUMA placement | one NUMA domain, CPU and memory bound to it | one NUMA domain, CPU and memory bound to it |
| torch build fingerprint (sha256[:16] of the config string) | 13685899706da02a | 1295358a4fe2c5e1 |
| cpu capability reported by torch | DEFAULT | DEFAULT |

## 2. Test selection

22 files: `tests/test_gemm_step.py`, `tests/test_suboff_ad.py`, `tests/test_mixed_ad.py`, `tests/test_autograd_path.py`, `tests/test_autograd.py`, `tests/test_common_bgk_gemm.py`, `tests/test_common_fused_bgk_gemm.py`, `tests/test_common_mixed_gemm.py`, `tests/test_common_split_gemm.py`, `tests/test_common_rlbm_gemm.py`, `tests/test_common_trt_gemm.py`, `tests/test_common_mrt_dispatch.py`, `tests/test_conservative_mixed_gemm.py`, `tests/test_control_volume_autograd.py`, `tests/test_stream_autograd.py`, `tests/test_suboff_fast_cpu.py`, `tests/test_suboff_common_gemm_matrices.py`, `tests/test_suboff_common_step.py`, `tests/test_suboff_d3q19.py`, `tests/performance/test_d3q19_mrt_hot_path.py`, `tests/performance/test_performance_contracts.py`, `tests/test_assess_suboff_mixed_precision_pilot.py`.

Autodiff (AD), common-GEMM and SUBOFF fast-path test files named by the audit brief, completed with the remaining files matching tests/*fast* and tests/*suboff* that exercise the GEMM step, the fast CPU runner or the differentiable hull; capped at 22 files (<= 25). tests/test_suboff_multicard_invariants.py was dropped because it imports the multi-card example driver (a multi-GPU path, outside the CPU audit scope).

## 3. Compatibility matrix

| build | total | passed | failed | error | skipped | summed test time (s) |
|---|---|---|---|---|---|---|
| upstream_wheel | 234 | 231 | 0 | 0 | 3 | 326.7 |
| vendor_blas | 222 | 217 | 0 | 2 | 3 | 232.9 |

Per file (counts are passed/failed/error/skipped, then summed test time in seconds):

| file | upstream wheel | vendor BLAS |
|---|---|---|
| `tests/performance/test_d3q19_mrt_hot_path.py` | 4/0/0/0, 0.0 s | 4/0/0/0, 0.0 s |
| `tests/performance/test_performance_contracts.py` | 6/0/0/0, 0.0 s | 6/0/0/0, 0.0 s |
| `tests/test_assess_suboff_mixed_precision_pilot.py` | 3/0/0/0, 0.0 s | 3/0/0/0, 0.0 s |
| `tests/test_autograd.py` | 15/0/0/0, 7.1 s | 15/0/0/0, 7.9 s |
| `tests/test_autograd_path.py` | 50/0/0/3, 120.4 s | 50/0/0/3, 130.6 s |
| `tests/test_common_bgk_gemm.py` | 6/0/0/0, 0.1 s | 6/0/0/0, 0.1 s |
| `tests/test_common_fused_bgk_gemm.py` | 6/0/0/0, 0.1 s | 6/0/0/0, 0.1 s |
| `tests/test_common_mixed_gemm.py` | 3/0/0/0, 0.0 s | 3/0/0/0, 0.1 s |
| `tests/test_common_mrt_dispatch.py` | 3/0/0/0, 0.1 s | 3/0/0/0, 0.1 s |
| `tests/test_common_rlbm_gemm.py` | 6/0/0/0, 0.1 s | 6/0/0/0, 0.1 s |
| `tests/test_common_split_gemm.py` | 6/0/0/0, 0.1 s | 6/0/0/0, 0.1 s |
| `tests/test_common_trt_gemm.py` | 6/0/0/0, 0.1 s | 6/0/0/0, 0.1 s |
| `tests/test_conservative_mixed_gemm.py` | 3/0/0/0, 0.8 s | 3/0/0/0, 0.6 s |
| `tests/test_control_volume_autograd.py` | 2/0/0/0, 0.0 s | 2/0/0/0, 0.0 s |
| `tests/test_gemm_step.py` | 37/0/0/0, 8.1 s | 37/0/0/0, 8.7 s |
| `tests/test_mixed_ad.py` | 2/0/0/0, 0.1 s | 2/0/0/0, 0.1 s |
| `tests/test_stream_autograd.py` | 50/0/0/0, 90.4 s | 50/0/0/0, 83.6 s |
| `tests/test_suboff_ad.py` | 8/0/0/0, 5.4 s | 0/0/1/0, 0.0 s |
| `tests/test_suboff_common_gemm_matrices.py` | 7/0/0/0, 0.1 s | 7/0/0/0, 0.2 s |
| `tests/test_suboff_common_step.py` | 1/0/0/0, 0.2 s | 1/0/0/0, 0.2 s |
| `tests/test_suboff_d3q19.py` | 1/0/0/0, 0.1 s | 1/0/0/0, 0.1 s |
| `tests/test_suboff_fast_cpu.py` | 6/0/0/0, 93.2 s | 0/0/1/0, 0.0 s |

### 3.1 Non-passed tests and attribution

| build | test id | status | time (s) | category | note |
|---|---|---|---|---|---|
| upstream_wheel | `tests.test_autograd_path::test_cuda_parity_masked_rollout` | skipped | 0.00 | capability skip (CUDA-only test) | no CUDA device |
| upstream_wheel | `tests.test_autograd_path::test_bounded_cuda_parity` | skipped | 0.00 | capability skip (CUDA-only test) | no CUDA device |
| upstream_wheel | `tests.test_autograd_path::test_bounded_box_cuda_parity` | skipped | 0.00 | capability skip (CUDA-only test) | no CUDA device |
| vendor_blas | `tests.test_suboff_ad (collection)` | error | 0.00 | environment: declared dependency missing | matplotlib is a declared hard dependency of the package but is absent from the vendor build's interpreter; tensorlbm.diff_voxelize imports tensorlbm.ai at module import, whose cylinder_multimodal_data imports matplotlib.image. The module therefore cannot be collected (source-level hard import, recorded not fixed). |
| vendor_blas | `tests.test_suboff_fast_cpu (collection)` | error | 0.00 | environment: declared dependency missing | matplotlib is a declared hard dependency of the package but is absent from the vendor build's interpreter; tensorlbm.diff_voxelize imports tensorlbm.ai at module import, whose cylinder_multimodal_data imports matplotlib.image. The module therefore cannot be collected (source-level hard import, recorded not fixed). |
| vendor_blas | `tests.test_autograd_path::test_cuda_parity_masked_rollout` | skipped | 0.00 | capability skip (CUDA-only test) | no CUDA device |
| vendor_blas | `tests.test_autograd_path::test_bounded_cuda_parity` | skipped | 0.00 | capability skip (CUDA-only test) | no CUDA device |
| vendor_blas | `tests.test_autograd_path::test_bounded_box_cuda_parity` | skipped | 0.00 | capability skip (CUDA-only test) | no CUDA device |

217 test ids pass on both builds; the upstream wheel build additionally passes the 14 tests of the two modules the vendor build cannot import. No numerical-tolerance, dtype/operator, performance-assertion, compiler or thread-oversubscription failure was observed in either build. The only non-passed outcomes are the CUDA-only skips (both builds) and the two collection errors of the vendor build caused by the missing declared dependency matplotlib.

## 4. Single-NUMA-domain baseline ledger

timings are the median over the alternating rounds of the per-round median; checksums are compared within and across builds to separate numerical from timing effects

Timings are steady-state with respect to the process: one case per process, the BLAS / OpenMP thread pools are spun for 3 s, every timed row is preceded by 8 s of the same operator, and the three rounds alternate the two builds. The autodiff rows, the one-thread rows and the capability probe come from the preceding run with all cases in one process (mixed protocol); they are stable across its rounds except the upstream-wheel stand-in autodiff step, which was timed twice as slow in the round where it ran before the memory-heavy case. Two earlier ledgers are kept as the record of the measurement-validity work: `single_domain_ledger_cold.json` (no warm-up) and `single_domain_ledger_mixed.json` (mixed protocol, which also contains the fast regime of the upstream wheel build). The raw per-round files are in `rounds/`.

Stationarity of the timed calls (median of the second half over the median of the first half, worst row): 0.923 (upstream_wheel@t37, `case=proxy_collision_forward|L=60.0|form=split|dtype=float32`).

Recorded case errors for vendor_blas@t24: ad_step, gemm_step (see the per-round files in `rounds/`).

### 4.1 GEMM step forward on the production grid (37 / 24 threads); `proxy_*` rows use the analytic spheroid stand-in

| case | L | form | cells | upstream ms | vendor ms | vendor/upstream | upstream MLUPS | vendor MLUPS | max rel. checksum diff |
|---|---|---|---|---|---|---|---|---|---|
| collision_forward | 40.0 | packed | 1693440 | 22.24 | - | - | 76.1 | - | - |
| collision_forward | 40.0 | split | 1693440 | 37.58 | - | - | 45.1 | - | - |
| collision_forward | 60.0 | packed | 5715360 | 49.05 | - | - | 116.5 | - | - |
| collision_forward | 60.0 | split | 5715360 | 64.59 | - | - | 88.5 | - | - |
| step_forward | 40.0 | packed | 1693440 | 52.06 | - | - | 32.5 | - | - |
| step_forward | 40.0 | split | 1693440 | 63.84 | - | - | 26.5 | - | - |
| step_forward | 60.0 | packed | 5715360 | 89.71 | - | - | 63.7 | - | - |
| step_forward | 60.0 | split | 5715360 | 110.57 | - | - | 51.7 | - | - |
| proxy_collision_forward | 40.0 | packed | 1693440 | 22.45 | 25.75 | 1.15 | 75.4 | 65.8 | 0.000e+00 |
| proxy_collision_forward | 40.0 | split | 1693440 | 37.53 | 38.99 | 1.04 | 45.1 | 43.4 | 0.000e+00 |
| proxy_collision_forward | 60.0 | packed | 5715360 | 51.85 | 56.34 | 1.09 | 110.2 | 101.4 | 0.000e+00 |
| proxy_collision_forward | 60.0 | split | 5715360 | 78.85 | 83.69 | 1.06 | 72.5 | 68.3 | 0.000e+00 |
| proxy_step_forward | 40.0 | packed | 1693440 | 59.23 | 69.99 | 1.18 | 28.6 | 24.2 | 0.000e+00 |
| proxy_step_forward | 40.0 | split | 1693440 | 74.12 | 77.36 | 1.04 | 22.8 | 21.9 | 0.000e+00 |
| proxy_step_forward | 60.0 | packed | 5715360 | 91.85 | 99.23 | 1.08 | 62.2 | 57.6 | 0.000e+00 |
| proxy_step_forward | 60.0 | split | 5715360 | 113.33 | 125.23 | 1.11 | 50.4 | 45.6 | 0.000e+00 |

`collision_forward` is `collide_gemm` alone, `step_forward` the full `differentiable_step_gemm` (collision, soft mix, streaming, walls, inlet, outlet) with a precomputed band plan; ms is the median over the alternating rounds of the per-round median of ten timed calls.

### 4.2 Autodiff step (window W = 1, split form, checkpointing off, fp32 state, fp64 backward GEMM)

| build | L | forward (s) | backward (s) | total (s) | Cd | dCd/d(l/d) | dCd/d(nose) | dCd/d(stern) | peak RSS (GB) |
|---|---|---|---|---|---|---|---|---|---|
| upstream_wheel | 40.0 | 0.577 | 0.154 | 0.718 | 3.231e+01 | -2.650e+01 | -1.527e+00 | -3.767e+00 | 3.26 |
| upstream_wheel | 60.0 | 1.535 | 0.221 | 1.754 | 3.189e+01 | -2.638e+01 | -1.578e+00 | -3.929e+00 | 9.08 |

forward (s) covers the SDF -> weight graph, the rest initial field and one step with the autograd graph; backward (s) is `loss.backward()` of the window-mean drag coefficient.

### 4.2b Autodiff step on the spheroid stand-in (same operators, weight field as the gradient target)

| build | L | forward (s) | backward (s) | total (s) | Cd | sum dCd/dw | max abs dCd/dw | peak RSS (GB) |
|---|---|---|---|---|---|---|---|---|
| upstream_wheel | 40.0 | 0.049 | 0.045 | 0.093 | 1.021e+00 | -4.808e+03 | 2.842e-03 | 9.05 |
| upstream_wheel | 60.0 | 0.096 | 0.138 | 0.234 | 6.339e-01 | -4.809e+03 | 8.419e-04 | 9.05 |
| vendor_blas | 40.0 | 0.088 | 0.102 | 0.189 | 1.021e+00 | -4.808e+03 | 2.842e-03 | 3.24 |
| vendor_blas | 60.0 | 0.157 | 0.201 | 0.360 | 6.339e-01 | -4.809e+03 | 8.419e-04 | 4.28 |

Largest relative difference between the two builds over the autodiff scalars (Cd and the four shape gradients, both grid sizes): 1.167e-07 (loss_cd).

### 4.3 Collision GEMM shapes, N = cells of L = 40

| threads | shape | m x k x n | upstream ms | upstream GFLOP/s | upstream GB/s | vendor ms | vendor GFLOP/s | vendor GB/s | vendor/upstream time |
|---|---|---|---|---|---|---|---|---|---|
| 1 | moments_4x19_19xN | 4 x 19 x 1693440 | 14.599 | 17.6 | 10.7 | 10.284 | 25.0 | 15.1 | 0.704 |
| 1 | packed_19x29_29xN | 19 x 29 x 1693440 | 71.255 | 26.2 | 4.6 | 34.247 | 54.5 | 9.5 | 0.481 |
| 1 | split_19x4_4xN | 19 x 4 x 1693440 | 23.504 | 11.0 | 6.6 | 13.030 | 19.8 | 12.0 | 0.554 |
| 37 / 24 | moments_4x19_19xN | 4 x 19 x 1693440 | 0.990 | 259.9 | 157.3 | 0.939 | 274.1 | 165.9 | 0.948 |
| 37 / 24 | packed_19x29_29xN | 19 x 29 x 1693440 | 8.482 | 220.0 | 38.3 | 9.034 | 206.6 | 36.0 | 1.065 |
| 37 / 24 | split_19x4_4xN | 19 x 4 x 1693440 | 7.338 | 35.1 | 21.2 | 7.267 | 35.4 | 21.4 | 0.990 |

GB/s is the minimal traffic of the GEMM (read A, read B, write C) divided by the median time.

| shape | upstream: 1 thread -> 37 threads speedup | vendor: 1 thread -> 24 threads speedup |
|---|---|---|
| moments_4x19_19xN | 14.7 | 11.0 |
| packed_19x29_29xN | 8.4 | 3.8 |
| split_19x4_4xN | 3.2 | 1.8 |

The two builds are run at their recommended domain thread counts (37 and 24), so the vendor/upstream column mixes the BLAS difference with the thread-count difference; the one-thread rows isolate the BLAS.

### 4.4 Dense square GEMM (4096 x 4096)

| threads | dtype | upstream ms | upstream GFLOP/s | vendor ms | vendor GFLOP/s | vendor/upstream time |
|---|---|---|---|---|---|---|
| 1 | float32 | 1784.9 | 77.0 | 481.4 | 285.5 | 0.270 |
| 1 | float64 | 3690.4 | 37.2 | 965.9 | 142.3 | 0.262 |
| 37 / 24 | float32 | 95.9 | 1433.6 | 37.2 | 3693.5 | 0.388 |
| 37 / 24 | float64 | 148.0 | 928.5 | 66.0 | 2082.2 | 0.446 |

### 4.5 Comparison with the prior readings quoted in the audit brief

| build | threads | row | metric | prior reading | this ledger | relative deviation | within 3 % |
|---|---|---|---|---|---|---|---|
| upstream_wheel | 1 | `case=dense_gemm|dtype=float64|n=4096` | gflops | 34.0 | 37.2 | 9.5 % | no |
| upstream_wheel | 37 | `case=dense_gemm|dtype=float64|n=4096` | gflops | 873.0 | 928.5 | 6.4 % | no |
| vendor_blas | 1 | `case=dense_gemm|dtype=float64|n=4096` | gflops | 105.0 | 142.3 | 35.5 % | no |
| vendor_blas | 24 | `case=dense_gemm|dtype=float64|n=4096` | gflops | 2089.0 | 2082.2 | -0.3 % | yes |
| upstream_wheel | 37 | `case=gemm_collision_forward|L=40.0|form=packed|dtype=float32` | median_ms | 14.1 | 22.2 | 57.8 % | no |

- L=120 adjoint-shape readings (0.93 s forward step; 6.44 s AD step with W=4; 3.4-3.5 s AD step with W=1) use a 45.7M-cell grid spread over 4 domains / 148 threads; the L=40 and L=60 single-domain rows of this ledger are a different case and are not compared with them.
- The earlier suite reading (11 gemm/suboff files, 87 passed, 211 s at 32 threads) is a different file set and thread count than this audit's 22-file selection.

### 4.6 Capability probe (paths the test selection does not exercise)

| build | probe | supported | detail | indicative GFLOP/s |
|---|---|---|---|---|
| upstream_wheel | int_mm | yes | dtype=torch.int32 | - |
| upstream_wheel | mm_bfloat16 | yes | dtype=torch.bfloat16 | 58.8 |
| upstream_wheel | mm_float16 | yes | dtype=torch.float16 | 1.2 |
| upstream_wheel | mm_float32_reference | yes | dtype=torch.float32 | 75.7 |
| upstream_wheel | mm_out_dtype_float32 | no | NotImplementedError: Could not run 'aten::mm.dtype' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during t | - |
| upstream_wheel | torch_compile | no | InductorError: InvalidCxxCompiler: No working C++ compiler found in torch._inductor.config.cpp.cxx: (None, 'g++')

Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (plea | - |
| vendor_blas | int_mm | yes | dtype=torch.int32 | - |
| vendor_blas | mm_bfloat16 | yes | dtype=torch.bfloat16 | 362.7 |
| vendor_blas | mm_float16 | yes | dtype=torch.float16 | 1.3 |
| vendor_blas | mm_float32_reference | yes | dtype=torch.float32 | 262.6 |
| vendor_blas | mm_out_dtype_float32 | no | NotImplementedError: Could not run 'aten::mm.dtype' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during t | - |
| vendor_blas | torch_compile | yes | graph built and ran | - |

One thread, one warm-up and one timed product: the GFLOP/s column is indicative only.

| build | bf16 / fp32 speed | fp16 / fp32 speed | mm(out_dtype=) | _int_mm | torch.compile |
|---|---|---|---|---|---|
| upstream_wheel | 0.777 | 0.015 | no | yes | no |
| vendor_blas | 1.381 | 0.005 | no | yes | yes |

## 5. Site-neutral test changes

No test file was changed. The 217 tests collected on both builds pass on both builds without any relaxation, so no capability probe was needed for an unsupported dtype or operator; the selected files contain no timing or 'one build is faster' assertion (see selection_no_perf_assertions.txt); and the two vendor-build collection errors come from a declared hard dependency (matplotlib) missing in that interpreter, which a skip would hide rather than fix. Source-level findings are recorded in attribution.json for scheduling.

## 6. Negative results and blockers

- The vendor build's interpreter (python 3.11.6) has no matplotlib, a declared hard dependency of the package; no matplotlib for that interpreter exists on the node, so tests/test_suboff_ad.py and tests/test_suboff_fast_cpu.py (14 tests on the upstream wheel build) could not be collected there. Minimal reproduction: `python -c "import tensorlbm.diff_voxelize"` raises ModuleNotFoundError: No module named 'matplotlib' through tensorlbm.ai.__init__ -> cylinder_multimodal_data. The source-level fix (lazy import of the plotting dependency) is out of scope for this audit and is recorded for scheduling.
- For the same reason the SUBOFF-geometry rows of the single-domain ledger (gemm_step / ad_step) could not be produced on the vendor build; the ledger reports them on the upstream wheel build only and adds the spheroid stand-in rows (same GEMM step and autodiff step operators, no CAD/SDF modules) on both builds.
- The first remote job (audit1_matrix) aborted the upstream-wheel matrix at collection because the staged snapshot lacked scripts/assess_suboff_mixed_precision_pilot.py, and its vendor-build runs all failed on the matplotlib import; both were fixed by restaging (audit1_main) and are kept here as the record of the failed run.
- Measurement validity, first attempt (single_domain_ledger_cold.json): without any warm-up the first case of a process was timed about three times slower than the same operator later in the same process.
- Measurement validity, second attempt (single_domain_ledger_mixed.json): with a 3 s warm-up but all cases in one process the position of a case inside the process decided whether it was timed in a slow or a fast regime (upstream wheel build: every case that ran after the autodiff case was about three times faster, in both round orders).
- Measurement validity, final protocol (this ledger): one case per process, 3 s of thread-pool warm-up and 8 s of the same operator before every timed row, three alternating rounds. In this protocol the upstream wheel build stays in the slow regime throughout (for example the (19x29)@(29xN) shape at 8.5 ms against 2.7 ms in the fast regime of the mixed run), while the vendor build is insensitive to it. The cause was not identified within this audit (thread or page placement inside the domain is the hypothesis); the ledger reports the fresh-process regime because a standalone run reproduces it and the prior readings quoted in the brief are closer to it. Pinning the threads of the upstream wheel build is the recommended follow-up.
- The collision-shape case originally built its operands through the SDF modules and failed on the vendor build (NameError) in audit1_proxy; it now builds them without those modules.

## 7. Machine-time ledger

| job | purpose | requested cores | memory | exclusive node | queue wait (s) | wall clock (s) | rc |
|---|---|---|---|---|---|---|---|
| `audit1_ledger2` | collision shapes with SDF-free operands and the capability probe | 256 | 200GB | yes | 573.3 | 604.3 | 0 |
| `audit1_ledger3` | mixed protocol with 3 s warm-up and alternating case order | 256 | 200GB | yes | 724.1 | 754.3 | 0 |
| `audit1_ledger4` | final ledger: one case per process, per-operator warm-up | 256 | 200GB | yes | 1267.0 | 1297.6 | 0 |
| `audit1_main` | compatibility matrix of both builds and first ledger attempt (no warm-up) | 256 | 200GB | yes | 1206.5 | 1236.7 | 0 |
| `audit1_matrix` | first attempt: upstream-wheel matrix aborted at collection (stage lacked a script), vendor runs failed on the missing dependency; superseded | 256 | 200GB | yes | 512.7 | 551.1 | 0 |
| `audit1_proxy` | spheroid stand-in cases added; still mixed protocol | 256 | 200GB | yes | 603.9 | 634.5 | 0 |

Total wall clock of all jobs: 5078.5 s (1.411 node-hours at 256 requested cores).

## 8. Reproduction

```bash
# tests, one NUMA domain, intra-op threads pinned (upstream wheel: 37, vendor build: 24 with
# OMP_PROC_BIND=close OMP_PLACES=cores); the thread environment of the scheduler must be overridden
python -m pytest -q -rA --continue-on-collection-errors --junitxml=matrix.xml <selection files>
python3 docs/evidence/cpu_compat_audit/junit_to_matrix.py.txt --junit matrix.xml \
    --build-label upstream_wheel --info info_upstream_wheel.json --out matrix_upstream_wheel.json
# single-domain ledger: one case per process, 3 s thread-pool warm-up, 8 s of the same operator
# before every timed row, three rounds alternating the two builds
python benchmarks/cpu_single_domain_baseline.py --build-label upstream_wheel --threads 37 \
    --cases gemm_step --L 40 60 --warmup-seconds 3 --op-warmup-seconds 8 --out base_upstream_wheel_t37_gemm_step_r1.json
python benchmarks/cpu_single_domain_baseline.py --build-label upstream_wheel --threads 37 \
    --cases proxy_step,proxy_ad,collision_shapes,dense_gemm --warmup-seconds 3 --op-warmup-seconds 8 \
    --out base_upstream_wheel_t37_rest_r1.json
python benchmarks/cpu_single_domain_baseline.py --build-label upstream_wheel --threads 1 \
    --cases collision_shapes,capability_probe,dense_gemm --out base_upstream_wheel_t1_r1.json
python3 docs/evidence/cpu_compat_audit/merge_ledger.py.txt --in-dir <dirs, later overrides> \
    --out single_domain_ledger.json
python3 docs/evidence/cpu_compat_audit/render_doc.py.txt --evidence-dir docs/evidence/cpu_compat_audit \
    --out docs/cpu_build_compat_matrix.md
python3 docs/evidence/cpu_compat_audit/make_figures.py.txt --matrix-b docs/evidence/cpu_compat_audit/matrix_upstream_wheel.json \
    --matrix-c docs/evidence/cpu_compat_audit/matrix_vendor_blas.json \
    --ledger docs/evidence/cpu_compat_audit/single_domain_ledger.json --out-dir /tmp/figs
```
