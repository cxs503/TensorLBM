# Mixed-precision VJP wrapper overhead: CPU A/B evidence

## 1. Case introduction

The mixed-precision path keeps the D3Q19 GEMM collision forward in FP64 while
using an approximate FP32 vector-Jacobian product for a constant left matrix.
The controlled workload is a `4 x 19` FP64 left matrix times a `19 x 4096` FP64
state, representative of the moment projection in the collision.  The decision
is whether removing avoidable Python/autocast work from the VJP wrapper reduces
wall time without changing the forward value or gradient.

## 2. Method

Three scopes run in one process with identical inputs and thread count:
`torch_mm_fp64`, the pre-optimization `legacy_mixed_fp32` public wrapper, and
the optimized `mixed_mm(..., "float32")` wrapper.  Each scope performs
30 warmups and 7 repeats of
1500 VJPs; scope order rotates deterministically
between repeats.  Forward and backward times are accumulated separately.

The optimization (1) enters a disabled-autocast context only when autocast is
active, (2) converts the constant left matrix once in the forward graph and
saves its low-precision transpose for backward while retaining the original
tensor for mutation checks, (3) uses a layout-aware CPU `linear` call for
short-row products, and (4) lets autograd cast the FP32 VJP result back to the
FP64 input dtype.  Other shapes and non-CPU devices keep the `torch.mm` VJP.

## 3. Results

Reproduce with `PYTHONPATH=src python3 examples/theme-adapp-1229-1651-08_mixed_vjp_bench.py --out docs/theme-adapp-1229-1651-08_mixed_vjp/results.json`.

| scope | forward median (us) | backward median (us) | total median (us) | total min-max (us) |
|---|---:|---:|---:|---:|
| raw FP64 torch.mm | 191.840 | 381.422 | 573.779 | 553.124-596.783 |
| legacy FP32 VJP wrapper | 248.603 | 454.542 | 702.478 | 689.270-717.283 |
| optimized FP32 VJP wrapper | 251.203 | 394.692 | 645.644 | 635.793-666.918 |

The optimized wrapper reduces total median wall time by **8.09%**
relative to the legacy wrapper; the predeclared gate was 5.0%.
Forward and gradient are bitwise identical: maximum absolute differences are
0.0e+00 and 0.0e+00.
The raw FP64 scope takes **0.889x** the optimized mixed
wrapper's time; the optimized mixed wrapper is **12.5% slower**
than raw FP64 on this CPU workload.  This result is therefore a wrapper-overhead
reduction, not a claim that FP32 VJP beats FP64 here.

A production-path smoke check gives: L=12, 4 steps, no checkpoint: C_D absolute error 0.000e+00; shape-gradient relative error 1.220e-08.

## 4. Figure

![Forward and backward wall time for three VJP scopes](theme-adapp-1229-1651-08_mixed_vjp.png)

The bars stack measured forward and backward medians; black intervals show the
minimum and maximum total time across repeats.  This is a backend microbenchmark,
not a flow-field simulation, so no velocity/pressure field cloud is applicable.

## 5. Notes and limitations

- An initial pilot compared a bare legacy autograd function with the optimized
  public wrapper and failed the 5% gate.  The legacy scope was corrected to
  include the same environment and argument validation as the public wrapper;
  the final comparison is like-for-like.
- The `linear` layout is restricted to CPU products with at most four contracted
  rows.  Wider products retain `torch.mm` to avoid changing accumulation order.
- The converted transpose is an extra saved tensor; the original is retained for
  mutation checks, so saved left-matrix memory grows by one low-precision copy.
  Collision matrices are small; large-matrix memory was not benchmarked.
- GPU execution was not run.  BF16 CUDA behavior was not benchmarked.
- Timing is specific to the recorded shape, thread count, and CPU runner; it is
  not a physical validation result.

## 6. Error judgment

- Forward value versus legacy wrapper: bitwise equal, error 0.
- Gradient versus legacy wrapper: bitwise equal, error 0.
- Performance gate: 8.09% reduction versus 5% required — pass.
- Production smoke gradient versus FP64: L=12, 4 steps, no checkpoint: C_D absolute error 0.000e+00; shape-gradient relative error 1.220e-08. The relative gradient
  error is below 3%.
- A physical-error `<3%` statement is not applicable because this task has no
  experimental or analytical physical reference; the acceptance evidence is
  bitwise numerical parity plus a same-job timing baseline.

Test evidence: exit code 0; 18 passed; 18 passed, 1 warning in 4.37s
