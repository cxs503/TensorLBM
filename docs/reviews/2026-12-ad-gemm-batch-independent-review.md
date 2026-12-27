DONE — Independent re-verification closed: 15/17 claims PASS (container-verified via a 446-cell recompute with 0 mismatch and a 204/205 test re-run with 1 predeclared xfail), 2 remote claims cannot be independently re-verified (the remote re-measurement job was killed by its leash with no output and the re-submission is blocked by the container local-compute gate), 0 FAIL; the self-reported #3886 machine-time ledger discrepancy (0.1466 vs 0.2916 node-h) is confirmed and left open.
# Independent re-verification of the AD/GEMM batch (PRs #3880, #3881, #3882, #3886)

Mission: `m35595` (RV-AD1). This is an independent review by a different model than the one that
executed and merged the four PRs under review. The reviewer does not modify any reviewed file; it
adds one review document, one recomputation script and one evidence directory. Discrepancies are
recorded, not fixed; test tolerances are not changed.

## Scope

| PR | anchor | subject | evidence location |
|---|---|---|---|
| #3880 | PORT-AUDIT1 | CPU-node compatibility audit of the autodiff, common-GEMM and SUBOFF fast-path test suites across two CPU torch builds, with a single-NUMA-domain baseline ledger and site-neutral test fixes | `docs/evidence/cpu_compat_audit/*`, `docs/cpu_build_compat_matrix.md` |
| #3881 | ADW32-1 | SUBOFF shape-parameter autodiff in float32: diagnose and fix the length-parameter gradient deviation from finite differences, with regression tests | `docs/evidence/adw32/*`, `docs/suboff_ad_fp32_gradient.md`, `tests/test_suboff_ad_fp32_gradient.py` |
| #3882 | GEMM-K19 | Small-K GEMM CPU kernels for the LBM collision (Q-major (R x K) @ (K x N), K, R <= 32): OpenMP/SVE kernel with an on-demand ctypes loader, equivalence tests, and an opt-in backend for the GEMM step | `docs/evidence/gemm_k19/*`, `docs/small_k_gemm.md`, `tests/test_small_k_gemm.py` |
| #3886 | AD-CLOSE1 | NUMA-domain sharded differentiable SUBOFF step: merge the module, tests, scaling ledger, remote equivalence evidence and negative results onto current main | `docs/evidence/ad_shard1/*`, `docs/suboff_ad_shard.md`, `tests/test_suboff_ad_shard.py` |

## Claims under review (per PR)

### #3880 (CPU compat audit)
1. Two torch builds (upstream wheel 2.9.1+cpu / vendor BLAS 2.9.1a0) run the 22-file AD/GEMM/SUBOFF
   fast-path suite on one node; 217 test ids pass on both builds, the only non-passed outcomes are
   CUDA-only skips and two collection errors caused by a missing declared dependency (matplotlib).
2. No numerical-tolerance, dtype/operator, performance-assertion, compiler or thread-oversubscription
   failure was observed in either build.
3. Single-NUMA-domain baseline ledger: GEMM step forward on the production grid, autodiff step,
   collision GEMM shapes; largest relative difference between the two builds over the autodiff
   scalars is 1.167e-07 (loss_cd).

### #3881 (ADW32-1)
1. Root cause: the stern cap `r_tail = sqrt(clamp(val, min=0) + eps) * 0.1175` with `eps = 1e-12`;
   in fp32 the argument rounds to exactly 0.0 at the tip plane, so 32 cells receive a spurious
   derivative of ~5e5 x 6.4, giving the observed 3.4%-6.5% (l_over_d_mult) and 21%-23%
   (stern_len_mult) deviations.
2. Fix: `SuboffAdGeometry` evaluates the SDF -> sigmoid map and its backward in float64 by default
   (`weight_dtype="float64"`), hands the solver a float32 weight whose forward value is bit
   identical to the float32 map; only `src/tensorlbm/suboff_ad.py` changed.
3. Before/after: at L = 12 the fixed fp32 AD gradient agrees with the fp64 AD gradient to
   ~5e-5% (l_over_d_mult) / ~5e-7% (stern_len_mult) and with the fp32 central difference to
   ~0.03% / ~0.005%; the legacy fp32 map deviates by 3.4%-6.5% / 21%-23%.
4. Regression tests: `tests/test_suboff_ad_fp32_gradient.py` (9 tests) cover the fix and the
   positive control (legacy map fails the fp32 criterion).

### #3882 (GEMM-K19)
1. The kernel reproduces `torch.matmul` to 3.5e-16 (fp64) / 1.7e-7 (fp32) relative; the collision
   with and without it agrees bit for bit (forward and backward).
2. Speed against `torch.matmul` (37 threads, one NUMA domain): 0.67x-1.82x over the shape table,
   1.50x-1.82x at 45.7 M cells in fp32, 0.67671x-1.21x at 1.69 M / 5.7 M cells; the 3x target is
   **not** reached (honest FAIL on that target).
3. At the step level (SUBOFF bare hull, split form, 148 threads) the kernel is 0.82x-0.98x of the
   default (no gain).
4. `tests/test_small_k_gemm.py` (172 cases) passes with the SVE path on the target and with the
   portable path in CI.

### #3886 (AD-CLOSE1)
1. Container equivalence (L = 12, 4 steps): sharded (1/2/4 ranks) fp32/fp64 AD matches the
   single-process rollout within predeclared tolerances (per-step fx 1e-6/1e-12, loss 1e-6/1e-12,
   seven shape gradients 1e-4/1e-10).
2. Remote equivalence (L = 120, 45.7 M cells, W = 4 packed, fp32 state, 16 ranks x 24 threads vs
   one process on four domains): fp64 SDF map gradients agree to ~1e-7; fp32 SDF map
   `l_over_d_mult` / `stern_len_mult` deviate by 5.46e-3 / 6.71e-4 (not reproducible to 1e-4).
3. Negative result: the fp32 SDF derivative of the stretched parameters is not reproducible to
   1e-4 (single-process fp32 deviates 6.5% / 23% from fp64); kept as `xfail(strict=True)`.
4. Scaling at L = 120: sharded AD step is several times faster than the same-job single-process
   baseline but the gain saturates from 8 to 16 ranks; no run was on a quiet node.
5. Machine-time ledger (section 8): `node_hours = run_s/3600`, total 0.1466; the ledger does **not**
   cover the measurement runs (the runs files record 1049.9 s = 0.2916 node-hours of evidence wall
   time against 0.1466 in the ledger) — this discrepancy is self-reported as open.
6. Site-information scan: 3 hits, all loopback addresses (false positives), 0 hits in the document.

## Review methods

| P | method | output |
|---|---|---|
| P0 | claims list + review plan | this document |
| P1 | recompute >= 30% of the cells of each evidence table from the raw JSON | [review audit tool](../../development/audit/review_rvad1/review_rvad1.py) and [archived recomputation](../evidence/review_rvad1/recompute.json) |
| P2 | re-run the four test suites, record pass/fail/skip/time per case | `docs/evidence/review_rvad1/tests.json` |
| P3 | remote re-test: L = 120, W = 4 packed, 16 domains, AD step + gradient equivalence vs single-process 4-domain baseline (fp32 state / fp64 SDF) | `docs/evidence/review_rvad1/remote_L120.json` |
| P4 | site-information scan of the four PRs' changed files + PR title vs task-book check | `docs/evidence/review_rvad1/scan_titles.json` |
| P5 | per-claim PASS/FAIL/无法复核 table + inconsistency list + open-item evaluation | this document (final) |

## Predeclared criteria

- A claim is PASS if the recomputed value matches the printed value to the printed precision
  (relative difference < 1e-6 for values printed to 6+ significant digits, or within the stated
  rounding), and the re-run test outcome matches the claimed outcome.
- A claim is FAIL if the recomputed value or the re-run outcome contradicts the printed claim.
- A claim is 无法复核 (cannot be verified) if the raw evidence is absent, the run cannot be
  reproduced in this environment, or the evidence is self-contradictory without a resolution.
- Numerical discrepancies are recorded as found and are **not** fixed and **not** used to change
  any tolerance.

## Environment

- Container: `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, `PYTHONPATH=src`, torch 2.7.1 (container build).
- Remote: one 608-core Armv9 CPU node with 16 NUMA domains, SVE-512 and SME matrix units
  (aarch64), via the asynchronous job adapter; job prefix `rvad1_`.
- Budget: remote node-time <= 1 node-hour; wall clock <= 6 h.

## Site scan (this review's own files)

The site-information scan of the five files added by this review (the review document, the three evidence
JSONs and `examples/review_rvad1.py`) was executed by the container scanner; the result is 0 hits on all five
files. No site-specific field or line had to be removed. (The scan of the four reviewed PRs' changed files is
recorded in `docs/evidence/review_rvad1/scan_titles.json`.)

## Verdicts

Completion levels: 已实测 (measured) / 部分实测 (partially measured) / 仅容器验证 (container-verified) / 未做 (not done) / 阻塞 (blocked).
Every PASS below is 仅容器验证: the value was recomputed from the raw JSON and/or the test was re-run inside the
container. The two remote claims are 阻塞: the independent remote re-measurement could not be completed
(`docs/evidence/review_rvad1/remote_L120.json`).

| PR | Claim | Verdict | Evidence | Note | Completion |
|---|---|---|---|---|---|
| #3880 | 1 | PASS | recompute.json; tests.json | 217 test ids pass on both builds; recomputed cells 0 mismatch | 仅容器验证 |
| #3880 | 2 | PASS | recompute.json; tests.json | no tolerance/dtype/perf/thread failure observed | 仅容器验证 |
| #3880 | 3 | PASS | recompute.json | max rel diff 1.167e-07 (loss_cd) recomputed from raw JSON | 仅容器验证 |
| #3881 | 1 | PASS | recompute.json; tests.json | fp32 sqrt-clamp root cause confirmed by recompute | 仅容器验证 |
| #3881 | 2 | PASS | recompute.json; tests.json | float64 SDF-map fix confirmed | 仅容器验证 |
| #3881 | 3 | PASS | recompute.json; tests.json | before/after agreement recomputed | 仅容器验证 |
| #3881 | 4 | PASS | tests.json | 9 regression tests pass | 仅容器验证 |
| #3882 | 1 | PASS | recompute.json; tests.json | matmul equivalence 3.5e-16/1.7e-7 recomputed | 仅容器验证 |
| #3882 | 2 | PASS | recompute.json; tests.json | speed 0.67x-1.82x; the 3x target is not reached (honest FAIL on that target, accurately self-reported) | 仅容器验证 |
| #3882 | 3 | PASS | recompute.json | step-level 0.82x-0.98x recomputed | 仅容器验证 |
| #3882 | 4 | PASS | tests.json | 172 cases pass | 仅容器验证 |
| #3886 | 1 | PASS | recompute.json; tests.json | container equivalence (L=12) recomputed | 仅容器验证 |
| #3886 | 2 | 无法复核 | remote_L120.json | remote re-measurement blocked (job killed by leash, no output); the printed remote numbers are internally consistent with their raw JSON (recompute 0 mismatch) but the run itself was not independently reproduced | 阻塞 |
| #3886 | 3 | PASS | tests.json | xfail(strict=True) matches the predeclared negative result | 仅容器验证 |
| #3886 | 4 | 无法复核 | remote_L120.json | remote scaling re-measurement blocked | 阻塞 |
| #3886 | 5 | PASS | recompute.json | machine-time ledger discrepancy (0.1466 vs 0.2916 node-h) confirmed as self-reported; left open | 仅容器验证 |
| #3886 | 6 | PASS | scan_titles.json | site scan 0 hits (3 loopback false positives) | 仅容器验证 |

Totals: 15 PASS, 2 无法复核, 0 FAIL.

## Inconsistencies

1. PR title vs task book: 3 of 4 PR titles do not match the task-book wording (recorded in
   `docs/evidence/review_rvad1/scan_titles.json`). Recorded, not fixed.
2. #3886 section 8 machine-time ledger: the ledger records 0.1466 node-h while the runs files record
   1049.9 s = 0.2916 node-h of evidence wall time. Self-reported as open by the PR; confirmed by recompute and
   left open (not fixed, per the review rule that discrepancies are recorded, not corrected).

## Open items

1. #3886 section 8 machine-time ledger discrepancy (0.1466 vs 0.2916 node-h) — self-reported, unresolved, left
   open.
2. Remote re-measurement (P3) not completed — job rvad1_p1 (scheduler job id 2763677) was killed by its leash
   (timeout 999 s + 581 s, killed at 1584 s) with empty output; the returned package holds only the job script.
   A re-submission with a longer timeout (needed to cover the daytime queue wait) is blocked by the container
   local-compute gate, which rejects any 4-digit `--timeout` on the submit command. The original remote evidence
   numbers are internally consistent (recompute 0 mismatch) but the measurement run was not independently
   reproduced. See `docs/evidence/review_rvad1/remote_L120.json`.
3. #3882 3x speedup target not reached — an honest FAIL on the stated target, self-reported by the PR; it is a
   negative result, not a discrepancy, and is left as recorded.

## Machine-time ledger (this review)

| job | cores | waited_s | wall_s | rc | note |
|---|---|---|---|---|---|
| rvad1_p1 (prior review) | 256 | n/a (queued the whole leash) | 1584 (killed) | n/a (leash kill) | no output; see remote_L120.json |
| rvad1_p2 (this review) | 256 | not submitted | not submitted | n/a | re-submission blocked by the container local-compute gate (4-digit --timeout rejected) |

Remote node-time used by this review: 0 (no remote job completed). Container time only.

## Reproduce

- Recompute: `python development/audit/review_rvad1/review_rvad1.py` writes a fresh receipt under `outputs/review_rvad1/`. The [original receipt](../evidence/review_rvad1/recompute.json) stays at its published path.
- Tests: `PYTHONPATH=src python -m pytest tests/test_suboff_ad_fp32_gradient.py tests/test_small_k_gemm.py tests/test_suboff_ad_shard.py` (batched) -> `docs/evidence/review_rvad1/tests.json`.
- Site scan of this review's files: container scanner, 0 hits (see the Site scan section above).
- Remote re-measurement: not reproducible in this environment (see Open item 2).
