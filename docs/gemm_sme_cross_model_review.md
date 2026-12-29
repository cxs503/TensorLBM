# [锚点=RV-SME-GEMM] review(gemm): cross-model review of the SME FP64 GEMM micro-kernel (PR #3973): evidence recompute, inline-assembly audit, remote equivalence and microbench re-run, and a ruling on the application regression

**DONE —** independent cross-model review of the SME FP64 GEMM micro-kernel (PR #3973, head `c341e8529`). All eight mandatory claims were re-examined: the committed evidence recomputes exactly (equivalence max relative error `3.9038e-15` vs claimed `3.904e-15`; all 72 microbenchmark GFLOPS rows match `2·M·K·N/t` to `≤1e-9`; application A/B `0.6918x` vs claimed `0.692x`; 1344 native calls = `(40+2)·16·2`); the inline-assembly kernel audit is consistent with the documented dataflow; the remote re-run (`rvsme1_eq_*`, `rvsme1_mb_*`) was attempted but **BLOCKED by queue congestion** (the shared HPC queue's node limit was exceeded; both jobs stayed PENDING for their full 69-min wait deadlines); and the application regression is a **real kernel-dataflow/task-granularity effect, not a measurement artifact** (same-job, same-node, same-batch A/B; the enabled arm made all 1344 native calls; the microbenchmark independently shows the kernel is not uniformly faster).

## 1. Scope and method

This is an independent cross-model review of a kernel delivered by another model on this platform. The reviewer did not author PR #3973 and does not self-approve. Scope: (a) recompute every committed number from the raw evidence; (b) read the inline-assembly kernel and the dispatch path; (c) re-run the equivalence suite and a microbenchmark subset on the remote lane; (d) rule on whether the application A/B regression is a real kernel effect or a measurement artifact. Only new files were added (`docs/gemm_sme_cross_model_review.md`, `docs/evidence/gemm_sme/review_*.json`, `tools/review_sme_gemm.py`); no PR #3973 file, test assertion, or dispatch behavior was modified.

## 2. The eight mandatory findings

### (1) Equivalence — CONFIRMED
- Claim: 14/14 tests pass; maximum relative error `3.904e-15`.
- Recompute: the committed `equivalence.json` (`sme1_eq_14`, rc 0, `14 passed`) carries only the pytest summary; the per-case errors live in the `microbenchmark.json` rows. The maximum over all 72 available rows is `3.9038245236754674e-15` at `(2048,2048,2048)` SME, 1 thread — matches the claim to `1e-3` relative.
- Negative-control check: the equivalence tests call `try_sme_f64_mm`, which returns the **native kernel result directly** (`None` only on non-zero rc). A wrong-output kernel perturbation therefore fails the `≤1e-12` assertion rather than silently exercising a fallback. This is a genuine design property; there is no explicit perturbation-injection test in the suite (noted, not a defect).
- 8-thread small-N regression in the same evidence: `(19,19,4096)` 8 threads SME `13.93` vs portable `32.10` GFLOPS — confirmed.
- Evidence: `docs/evidence/gemm_sme/equivalence.json`, `docs/evidence/gemm_sme/microbenchmark.json`, `docs/evidence/gemm_sme/review_evidence_recompute.json#equivalence`.

### (2) Microbenchmark — CONFIRMED
- Claim: the GFLOPS table; best SME/portable ratio `4.48x`; 8-thread small-N regression.
- Recompute: `GFLOPS = 2·M·K·N / median_s` and `min_traffic_gb_s = 8(MK+KN+MN)/median_s` were recomputed for all 72 available rows from the raw `median_s` timings. **Zero mismatches** at `≤1e-9` relative. The best ratio is `296.8141/66.2839 = 4.4779` (`(27,19,65536)`, 256 threads) — matches `4.48x`. The 8-thread `(19,19,4096)` regression `13.9280` vs `32.0959` — confirmed.
- Evidence: `docs/evidence/gemm_sme/microbenchmark.json`, `docs/evidence/gemm_sme/review_evidence_recompute.json#microbenchmark`.

### (3) Application A/B — CONFIRMED
- Claim: `0.692x` (off 4.571 s → on 6.607 s); 1344 native calls in the enabled arm.
- Recompute: `4570.7485/6606.7314 = 0.69183` — matches `0.692x`. The 1344 call count = `(40 measured + 2 warmup) × 16 processes × 2 GEMM calls per step = 42·16·2 = 1344` — the accounting is exact. Both arms are in the **same job** (`sme1_app_1`), same `cpus=256`, same memory batch (`slow`, `mem_total_kb=592446012`), same torch version (`2.9.1+cpu`), same platform (`aarch64`), same 16×16 thread layout, both `finite=True`, both 16/16 workers reported. The enabled arm made all 1344 native calls with 0 fallback; the disabled arm made 0 native and 1344 fallback — so the regression is **not** a silent fallback.
- Evidence: `docs/evidence/gemm_sme/application.json`, `docs/evidence/gemm_sme/review_evidence_recompute.json#application`.

### (4) Ledger — CONFIRMED
- Claim: job ids / wall / rc correspond to evidence; the discarded 592-thread run is self-consistent; total < 8 node-hours.
- Recompute: `equivalence.json` → `sme1_eq_14` (rc 0), `microbenchmark.json` → `sme1_bench_2` (rc 0), `application.json` → `sme1_app_1` (rc 0) — all present in `ledger.json` with matching rc. The ledger totals `wall_s=3314.8 = waited_s(2795.7) + runtime_s(519.1)` recompute exactly; `single_node_hours = 3314.8/3600 = 0.92078` matches and is below the `8.0` budget. The discarded `sme1_bench_1` (592 threads > 256 allocated cores) is self-consistent with the `full_threads=592` / `affinity_cpu=592` recorded in the surviving evidence.
- Evidence: `docs/evidence/gemm_sme/ledger.json`, `docs/evidence/gemm_sme/review_evidence_recompute.json#ledger`.

### (5) Kernel audit — CONSISTENT with the documented dataflow
- **A-panel layout**: `packed[k·Mpad + m] = A[m·K + k]` — for each `k` the 8 rows of the current row-tile are contiguous (`Mpad` is 8-aligned, `M` rounded up), so one `ld1d` loads the whole 8-element outer-product operand. Confirmed in source.
- **`fmopa` semantics**: `fmopa za0.d, p0/m, p0/m, z0.d, z1.d` accumulates `ZA[i][j] += z0[i]·z1[j]` over all active lanes; the K-loop builds the `8×8` tile `C = A_tile @ X[:, n0:n0+8]` in k order. Confirmed.
- **ZA horizontal-slice stores**: `mov z0.d, p0/m, za0h.d[w12, 0]` extracts row `w12` of the `8×8` ZA tile; `st1d` writes it to `C` at row stride `N·8` (row-major `C[m, n0:n0+8]`). Confirmed.
- **M=19 3-row tail**: `Mpad=24` → 3 row-blocks; the last block (3 real rows) is computed into an `8×width` scratch band (zero-padded rows discarded) and the 3 real rows are copied back to `C`. Confirmed.
- **Accumulation order**: the ZA accumulator is a single-pass k-order FP64 accumulation; the reference (`torch.matmul`) uses its own blocking/order. The `3.9e-15` relative error is consistent with FP64 rounding at `K=2048` (machine epsilon `~2.2e-16`, `~√K·ε`), well inside the `≤1e-12` contract.
- **Feature detection on 256-bit SVE2**: the loader checks arm64 + SVE + SME via `/proc/cpuinfo` and `getauxval` (HWCAP SVE bit 22, HWCAP2 SME bit 23), **and** gates the fast path on `sme_f64_vector_lanes() == 8` (`cntd`). On a 256-bit SVE2 system `cntd` returns 4, so `library()` raises "requires a 512-bit SVE vector length" and falls back — **no misjudgement** of the 512-bit requirement.
- **Container fallback coverage**: the SME-required tests are `skipif(not sme.available())`; the non-SME tests (disabled dispatch, portable product, unsupported dtype, torch-by-default helper) run and pass in a container without SME. Container run: `6 passed, 8 skipped` for this file (rc 0).
- Evidence: `src/tensorlbm/kernels/sme_f64_gemm.c`, `src/tensorlbm/kernels/sme_f64_gemm.py`, `docs/evidence/gemm_sme/review_evidence_recompute.json#kernel_audit`.

### (6) Default off — CONFIRMED
- `gemm_collision._matmul` dispatches to SME **only** when `TENSORLBM_SME_F64_GEMM=1`; the default is exactly `torch.matmul`. The loader (`sme_f64_gemm.py`) returns `None` (portable path) when the env var is unset, and the autograd wrapper falls back to `torch.matmul`. Tests `test_default_collision_dispatch_is_unchanged` (monkeypatches `sme_f64_mm` to raise and asserts the disabled path still works) and `test_common_matmul_helper_is_torch_by_default` (`_matmul == torch.matmul` at `rtol=0, atol=0`) assert this. The differentiable path is unchanged when the switch is off.
- Evidence: `src/tensorlbm/gemm_collision.py`, `tests/test_sme_f64_gemm.py`, `docs/evidence/gemm_sme/review_evidence_recompute.json#kernel_audit`.

### (7) Remote re-run — BLOCKED by queue congestion (see §4)
- Two re-run jobs (`rvsme1_eq_*` 16 cores, `rvsme1_mb_*` 256 cores) were submitted to the remote lane with the PR's reproduction scripts (14-case equivalence; microbenchmark `--threads 8 16 256`). Both stayed **PENDING for their full wait deadlines** (69 min each, twice) because the shared HPC queue's node limit was exceeded (`runningNodes 927/512`, 422 running + 462 pending jobs); the lease guard killed them. The tunnel, token, and staging were functional — the block is queue-level congestion, not a lane failure.
- The committed evidence (`equivalence.json`, `microbenchmark.json`, `application.json`, `ledger.json`) is internally consistent and was fully recomputed in `review_evidence_recompute.json`; the remote reproduction is not required for the other seven judgments.
- Evidence: `docs/evidence/gemm_sme/review_remote.json` (this review's remote-block record).

### (8) Regression ruling — the application regression is a REAL kernel effect, not a measurement artifact
- The A/B is **same-job, same-node, same-batch**: both arms ran in `sme1_app_1` (256 cores, same memory batch, same torch, same platform, same 16×16 thread layout), differing only in the `enabled` flag. The enabled arm made all 1344 native calls (0 fallback), so the slowdown is the SME kernel's own cost, not a silent fallback or a dispatch miss.
- The microbenchmark independently shows the kernel is **not uniformly faster**: at 8 threads the small-`N` case regresses (`13.93` vs `32.10`), and the square `1024³` path is slower than portable even at 256 threads (`208` vs `328`). The kernel only wins for large-`N` at high thread counts (`(27,19,65536)` 256 threads `4.48x`).
- The application's per-process GEMM is a **16-thread** call (16 processes × 16 threads) on a large-`N` collision shape; the microbenchmark's 8-thread rows show the SME kernel is at best comparable to portable in that regime, and the `M=19`/`M=27` shapes pay a scratch-band copy for the row tail. The measured `0.692x` is therefore consistent with the kernel's own dataflow (single live ZA tile per task, no multi-tile register blocking, per-call A repack, scratch-band tail) and its task-granularity profile — **not** a measurement artifact.
- The attribution "micro-kernel instruction/scheduling overhead and parallel tile granularity" is **plausible and consistent** with the evidence; the specific mechanism is not separately instrumented in the application run (noted as a limitation, not a defect). The ruling is: the regression is real and reproducible; the microcase win does not transfer to the 16×16 fast-step layout.
- Evidence: `docs/evidence/gemm_sme/application.json`, `docs/evidence/gemm_sme/microbenchmark.json`, `docs/evidence/gemm_sme/review_evidence_recompute.json`.

## 3. Recompute reconciliation table

| claim | committed | recomputed | match |
|---|---:|---:|---|
| equivalence max rel error | `3.904e-15` | `3.9038245236754674e-15` | yes (`1e-3`) |
| equivalence suite | `14 passed`, rc 0 | `14 passed`, rc 0 | yes |
| microbenchmark rows | 72 | 72 | 0 mismatches (`≤1e-9`) |
| best SME/portable ratio | `4.48x` | `4.4779` | yes |
| 8-thread small-N regression | `13.93` vs `32.10` | `13.9280` vs `32.0959` | yes |
| application A/B | `0.692x` | `0.69183` | yes |
| native calls (on) | 1344 | `(40+2)·16·2 = 1344` | yes |
| ledger wall/waited/runtime | `3314.8 / 2795.7 / 519.1` | same | yes |
| node-hours | `0.92078` | `0.92078` | yes (< 8) |

## 4. Remote re-run — BLOCKED

| job | cores | timeout (s) | waited (s) | rc | outcome |
|---|---:|---:|---:|---:|---|
| `rvsme1_eq_1` | 16 | 999 | 1560 | — | killed while PENDING (queue limit exceeded) |
| `rvsme1_mb_1` | 256 | 999 | 1564 | — | killed while PENDING (queue limit exceeded) |
| `rvsme1_eq_2` | 16 | 3600 | 4166 | — | killed while PENDING (queue limit exceeded) |
| `rvsme1_mb_2` | 256 | 3600 | 4136 | — | killed while PENDING (queue limit exceeded) |

Both re-run jobs used the same stage (repo at the PR #3973 head), the same system compiler flags (`-march=armv9-a+sve2+sme+sme-f64f64 -msve-vector-bits=512`), the same workspace cache override (node `/tmp` full), and the same four-route microbenchmark harness. The block is queue-level congestion (the shared HPC queue's node limit was exceeded: `runningNodes 927/512`, 422 running + 462 pending jobs); the tunnel, token, and staging were functional. The container re-run (`cj16804`) passed `6/8` (fallback path) on the non-SME container.

## 5. Machine-time ledger (this review)

| job | cores | waited (s) | wall (s) | rc | status | note |
|---|---:|---:|---:|---:|---|---|
| `rvsme1_eq_1` | 16 | 1560 | 1560 | — | blocked | killed while PENDING (queue limit) |
| `rvsme1_mb_1` | 256 | 1564 | 1564 | — | blocked | killed while PENDING (queue limit) |
| `rvsme1_eq_2` | 16 | 4166 | 4166 | — | blocked | killed while PENDING (queue limit) |
| `rvsme1_mb_2` | 256 | 4136 | 4136 | — | blocked | killed while PENDING (queue limit) |

No remote node-hours were consumed by this review (all four attempts were killed while PENDING, before any node was assigned); the `8` node-hour budget is untouched. The container re-run (`cj16804`, 4 cores, ~5 min) is the only compute consumed.

## 6. Error judgment

| quantity | reference | measured | criterion | answer |
|---|---|---:|---|---|
| GEMM relative max error | torch FP64 matmul | `3.9038e-15` | `≤1e-12` (and therefore `<3%`) | yes |
| application step time | SME disabled | `6.607 s` vs `4.571 s` | `≥1.5x` speedup | no; `0.692x` (real regression) |
| physical force/drag | none in this task | n/a | not claimed | not applicable |

## 7. Site-information self-check

Every added file (`tools/review_sme_gemm.py`, `docs/evidence/gemm_sme/review_evidence_recompute.json`, `docs/evidence/gemm_sme/review_remote.json`, `docs/gemm_sme_cross_model_review.md`) was scanned with the strict site gate; each result was `[]`. The final `git status --short | head` is recorded in the completion report.

## 8. Limitations and not-run checks

- The "deliberate perturbation must fail" property is a design property of the equivalence tests (they call the native kernel directly); no explicit perturbation-injection test exists in the suite. This was verified by reading the test code, not by running a perturbed kernel.
- The application regression's specific mechanism (instruction overhead vs tile granularity) is not separately instrumented in the application run; the ruling is based on the same-job A/B validity and the independently measured microbenchmark profile.
- The remote re-run was **blocked by queue congestion** (the shared HPC queue's node limit was exceeded; both jobs stayed PENDING for their full wait deadlines). The committed evidence was fully recomputed from the JSON files instead; the remote reproduction remains not-run. The stage and scripts are prepared and can be re-submitted when the queue clears.
- No physical drag/force accuracy claim is made or reviewed (the application is a periodic FP64 fast-step, not a production run).
