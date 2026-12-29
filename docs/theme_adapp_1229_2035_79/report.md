# Differentiable streaming table-cache benchmark

## 1. Case

FP64 D3Q19 soft-solid periodic steps use a fixed sphere weight, `tau=0.8`, and the scalar loss `sum(f_new * probe)`. The `6^3` and `8^3` grids are microbenchmarks of Python/autograd overhead, not physical-flow validation.

## 2. Method

Three scopes run in one process with rotating deterministic order: the eager soft-solid step, the GEMM step with historical per-call forward/inverse slice-table construction, and the production GEMM step with bounded table caches. Each sample is the mean wall time per forward-plus-backward call. Cached and legacy outputs and gradients must be bitwise equal; a random directional derivative is checked against a central difference.

## 3. Results

Cases: 2; passed: 2; failed: 0.

| grid | eager median (us) | legacy GEMM median (us) | cached GEMM median (us) | reduction | FD relative error | verdict |
|---|---:|---:|---:|---:|---:|---|
| 6^3 | 10268.943 | 7994.304 | 7562.286 | 5.404% | 4.432e-09 | PASS |
| 8^3 | 12112.346 | 8691.230 | 8289.560 | 4.622% | 1.702e-09 | PASS |

## 4. Figure

No field cloud is applicable: this is a backend microbenchmark. The table above is the primary comparison figure; raw per-repeat samples are in `results.json`.

## 5. Notes and limitations

- The cache stores only Python slice metadata and is bounded to 128 entries.
- The legacy scope patches table helpers, not numerical operators, so the comparison isolates metadata construction and reuse.
- Both scopes share the direct slice-assignment copy loop; the A/B result is therefore attributable to table caching rather than a copy-kernel change.
- Timings are specific to the recorded process, thread count and grid; they do not establish production-scale speedup or physical accuracy.
- Independent review is pending.

## 6. Error judgment

Minimum observed reduction: 4.622% (required 3.000%).
Maximum AD/FD directional relative error: 4.432e-09 (required <= 1.000e-06).
A physical-error `<3%` statement is not applicable because no experimental or analytical physical reference is used.
