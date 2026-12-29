# Portable BF16 GEMM with FP64 accumulation

## 1. Case and parameters

This task adds an instruction-set-independent CPU reference path for BF16
matrix multiplication.  The operator accepts finite CPU BF16 matrices,
converts each K-tile exactly to FP64, multiplies with the system FP64 BLAS, and
adds tile results in FP64.  A second wrapper quantizes FP32/FP64 source matrices
to BF16 before calling the accumulation operator.

The declared grid contains 12 deterministic shapes.  Inputs are
normal-distributed FP64 values with per-shape seeds recorded in the JSON
evidence.  The local evidence run used 1 thread, 7 timed
repeats after one warm-up, and `k_chunk=17`.

## 2. Method

1. Generate FP64 source matrices `A64` and `X64` with a deterministic seed.
2. Quantize both to BF16 to model the BF16 forward pass.
3. Convert bounded K-tiles of the BF16 matrices to FP64 and evaluate
   `torch.mm`; accumulate tile outputs in an FP64 result buffer.
4. Recompute every output independently with Python `math.fsum` over the
   scalar products of the same BF16 values.
5. Compare against the unquantized FP64 product to measure end-to-end BF16
   forward error.
6. Apply the predeclared gates: FP64 accumulation max-relative error
   `<= 1e-12` and BF16 forward max-relative error
   `<= 0.01`.

The max-relative metric is `max(abs(got-ref)) / max(abs(ref))`.  The evidence
validator rejects missing shapes, changed tolerances, non-finite values,
inconsistent raw maxima, altered medians, and false pass flags.  Timings cover
the full `bf16_forward_fp64_mm` wrapper, including source quantization.

## 3. Results

| M×K×N | FP64 accumulation max-rel | BF16 forward max-rel | Median ms | Pass |
|---|---:|---:|---:|:---:|
| 1×1×1 | 0.000e+00 | 6.770420e-04 | 0.281408 | True |
| 3×7×5 | 0.000e+00 | 6.203925e-04 | 0.282962 | True |
| 7×19×11 | 0.000e+00 | 2.859311e-03 | 0.353429 | True |
| 19×31×13 | 0.000e+00 | 2.230299e-03 | 0.365540 | True |
| 31×128×17 | 0.000e+00 | 2.227299e-03 | 0.881430 | True |
| 33×19×7 | 0.000e+00 | 2.971863e-03 | 0.359338 | True |
| 5×129×3 | 0.000e+00 | 2.179722e-03 | 0.749409 | True |
| 8×257×4 | 0.000e+00 | 1.802766e-03 | 1.315311 | True |
| 19×19×19 | 0.000e+00 | 3.566958e-03 | 0.359461 | True |
| 2×31×1 | 0.000e+00 | 6.089525e-03 | 0.360958 | True |
| 4×128×9 | 0.000e+00 | 2.160606e-03 | 0.767302 | True |
| 6×63×8 | 0.000e+00 | 2.660188e-03 | 0.485480 | True |

Summary values copied programmatically from
`docs/evidence/theme_siteadapt_1229_1646_02/bf16_fp64_equivalence.json`:

- shapes: 12
- maximum FP64 accumulation error: 0.0
- maximum BF16 forward error: 0.006089524636709694
- overall pass: True

The targeted test run reports 81 passed, 0 failed, 0 skipped;
raw output is in `docs/evidence/theme_siteadapt_1229_1646_02/container_tests.txt`.

The adjacent BF16/GEMM regression set reports 51 passed, 0 failed,
21 skipped; raw output is in
`docs/evidence/theme_siteadapt_1229_1646_02/regression_tests.txt`.

The strict site self-check reports 10/10 files with no
findings; see `docs/evidence/theme_siteadapt_1229_1646_02/site_gate.json`.

## 4. Figure policy

No flow-field figure is emitted because this is a linear-algebra operator task,
not a flow simulation.  The numerical comparison is fully represented by the
per-shape table and JSON evidence; substituting a field plot would be
misleading.

## 5. Notes and limitations

- This is a correctness reference path, not a claimed performance fast path.
  The microbenchmark times the full BF16-forward wrapper, including source
  quantization, FP64 tiled multiplication, and Python dispatch overhead.
- FP64 BLAS accumulation is not correctly rounded for every ill-conditioned
  input.  A dedicated counterexample test uses products
  `[1e16, 1, -1e16, 1]`: with `k_chunk=2`, the FP64 tile sum loses the unit
  terms and the independent `math.fsum` gate detects relative error 1.0.  The
  declared random-shape grid passes, but the operator must not be described as
  exact summation.
- BF16 forward error is dominated by input quantization, not FP64 accumulation.
- The container run validates the portable Python/FP64 path.  A separate small
  remote run succeeded on the `slow` node class with
  8 threads and 10 repeats; it reproduced
  12/12 passing shapes.  No speedup is inferred
  from cross-environment timings.

## 6. Remote small-run evidence

The remote run used the same operator and benchmark.  Its sanitized report is
`docs/evidence/theme_siteadapt_1229_1646_02/remote_equivalence.json`; scheduling metadata is
`docs/evidence/theme_siteadapt_1229_1646_02/remote_job.json`.

| Item | Value |
|---|---:|
| shapes passed | 12/12 |
| FP64 accumulation max error | 0.0 |
| BF16 forward max error | 0.006089524636709694 |
| node class | slow |
| cores | 8 |
| wall s | 72 |
| queue wait s | not exposed |
| rc | 0 |

## 7. Error judgment

- FP64 accumulation versus independent `math.fsum`: maximum error
  0.0 <= 1e-12 — PASS.
- BF16 forward versus unquantized FP64: maximum error
  0.006089524636709694 <= 0.01 — PASS.
- Explicit answer to “是否 <3%”: **yes for the BF16 forward comparison**;
  the maximum is 0.608952%.  The
  accumulation comparison is also below 3%.  No physical reference value is
  applicable to this operator-only task.

## 8. Reproduction

```bash
PYTHONPATH=src python3 -m pytest -q --disable-warnings \
  tests/test_theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py \
  tests/test_theme_siteadapt_1229_1646_02_bf16_fp64_benchmark.py

PYTHONPATH=src python3 benchmarks/theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py \
  --out docs/evidence/theme_siteadapt_1229_1646_02/bf16_fp64_equivalence.json \
  --threads 1 --repeats 7 --k-chunk 17
```
