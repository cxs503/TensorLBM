# Blocked FP64 GEMM and affinity smoke evidence

- Rows: 9
- Maximum relative error: 6.087e-16
- Leaf: portable
- Tolerance: 1.0e-12
- All affinity masks restored: True

| Shape | Block | Leaf | Affinity CPUs | Bound threads | Relative max error | Median (s) |
|---|---|---:|---:|---:|---:|---:|
| 19x19x257 | 8x8x32 | portable | 1 | 1 | 3.056e-16 | 7.645220e-03 |
| 19x19x257 | 16x16x64 | portable | 2 | 1 | 2.038e-16 | 1.858339e-03 |
| 19x19x257 | 32x32x128 | portable | 1 | 1 | 0.000e+00 | 2.584979e-04 |
| 27x19x257 | 8x8x32 | portable | 2 | 1 | 2.763e-16 | 1.011208e-02 |
| 27x19x257 | 16x16x64 | portable | 1 | 1 | 1.842e-16 | 1.857691e-03 |
| 27x19x257 | 32x32x128 | portable | 2 | 1 | 0.000e+00 | 2.991371e-04 |
| 64x64x64 | 8x8x32 | portable | 1 | 1 | 4.058e-16 | 1.373269e-02 |
| 64x64x64 | 16x16x64 | portable | 2 | 1 | 5.072e-16 | 1.745697e-03 |
| 64x64x64 | 32x32x128 | portable | 1 | 1 | 6.087e-16 | 5.140491e-04 |

Timings are descriptive single-process microbenchmark samples. No cross-node
performance claim is made, and no remote job was required for this smoke.
