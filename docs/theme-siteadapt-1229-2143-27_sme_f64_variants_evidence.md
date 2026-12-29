# Blocked FP64 GEMM and affinity smoke evidence

- Rows: 9
- Maximum relative error: 6.087e-16
- Leaf: portable
- Tolerance: 1.0e-12
- All affinity masks restored: True

| Shape | Block | Leaf | Affinity CPUs | Bound threads | Relative max error | Median (s) |
|---|---|---:|---:|---:|---:|---:|
| 19x19x257 | 8x8x32 | portable | 1 | 1 | 3.056e-16 | 2.853767e-02 |
| 19x19x257 | 16x16x64 | portable | 2 | 2 | 2.038e-16 | 2.061389e-03 |
| 19x19x257 | 32x32x128 | portable | 1 | 2 | 0.000e+00 | 2.582110e-04 |
| 27x19x257 | 8x8x32 | portable | 2 | 2 | 2.763e-16 | 1.191372e-02 |
| 27x19x257 | 16x16x64 | portable | 1 | 2 | 1.842e-16 | 4.330028e-03 |
| 27x19x257 | 32x32x128 | portable | 2 | 2 | 0.000e+00 | 2.834201e-04 |
| 64x64x64 | 8x8x32 | portable | 1 | 2 | 4.058e-16 | 6.188371e-02 |
| 64x64x64 | 16x16x64 | portable | 2 | 2 | 5.072e-16 | 1.958400e-03 |
| 64x64x64 | 32x32x128 | portable | 1 | 2 | 6.087e-16 | 1.740701e-03 |

Timings are descriptive single-process microbenchmark samples. No cross-node
performance claim is made, and no remote job was required for this smoke.
