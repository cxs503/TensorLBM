# BF16 VJP long-horizon error envelope

## Scope and method

This probe uses the real FP64 D3Q19 `differentiable_step_gemm` chain on a periodic [6, 6, 6] grid with `tau=0.9`. The forward pass is exact; only first-order backward matrix products are BF16-quantized. Three independent initial states are checked at 1, 10, 40, 80, 160, and 320 steps. The compared paths are single BF16, split BF16 with FP32 or FP64 accumulation, and triple-split BF16 with FP64 accumulation.

The split-BF16 acceptance envelope is empirical and was declared before the run: `relative_L2 <= 2.0e-05 + 5.0e-06 * steps`. It is not a theorem bounding the nonlinear rollout Jacobian. Relative-L2 error can amplify under cancellation, so absolute-L2 error is retained in the JSON evidence.

## Results

| seed | steps | single BF16 rel. L2 | split FP64 rel. L2 | split FP32 rel. L2 | FP32-vs-FP64 accum | triple FP64 rel. L2 | split envelope | pass |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8201 | 1 | 2.959696387e-03 | 5.159773962e-06 | 5.155233547e-06 | 2.353009016e-07 | 9.160561533e-09 | 2.500000000e-05 | PASS |
| 8201 | 10 | 1.971688299e-02 | 3.418016638e-05 | 3.398073333e-05 | 4.569674121e-06 | 7.232378047e-08 | 7.000000000e-05 | PASS |
| 8201 | 40 | 8.291822020e-02 | 1.474743078e-04 | 1.472995468e-04 | 4.656439043e-06 | 2.911872034e-07 | 2.200000000e-04 | PASS |
| 8201 | 80 | 1.297900091e-01 | 2.907423290e-04 | 2.904190720e-04 | 5.743879444e-06 | 5.794258672e-07 | 4.200000000e-04 | PASS |
| 8201 | 160 | 1.297900058e-01 | 4.658671683e-04 | 5.308548622e-04 | 7.480913931e-05 | 1.163446825e-06 | 8.200000000e-04 | PASS |
| 8201 | 320 | 1.297900058e-01 | 7.150963928e-04 | 5.378937360e-04 | 2.213775777e-04 | 2.317983630e-06 | 1.620000000e-03 | PASS |
| 8202 | 1 | 2.954134199e-03 | 4.975379770e-06 | 4.968821209e-06 | 3.709621799e-07 | 9.159013904e-09 | 2.500000000e-05 | PASS |
| 8202 | 10 | 1.952454589e-02 | 3.585476747e-05 | 3.658302699e-05 | 4.028792715e-06 | 7.000128280e-08 | 7.000000000e-05 | PASS |
| 8202 | 40 | 8.261390246e-02 | 1.461212412e-04 | 1.459505305e-04 | 5.134610147e-06 | 2.913683728e-07 | 2.200000000e-04 | PASS |
| 8202 | 80 | 1.314443952e-01 | 2.917844594e-04 | 2.899797827e-04 | 5.782578641e-06 | 5.835344403e-07 | 4.200000000e-04 | PASS |
| 8202 | 160 | 1.321030895e-01 | 4.850719876e-04 | 3.517913320e-04 | 1.469496475e-04 | 1.157706888e-06 | 8.200000000e-04 | PASS |
| 8202 | 320 | 1.321030895e-01 | 9.999743001e-04 | 3.614491742e-04 | 6.512829893e-04 | 2.233028768e-06 | 1.620000000e-03 | FAIL |
| 8203 | 1 | 2.965451077e-03 | 5.176478097e-06 | 5.201291573e-06 | 5.043591282e-07 | 9.481870635e-09 | 2.500000000e-05 | PASS |
| 8203 | 10 | 1.964464395e-02 | 3.578328735e-05 | 3.507839788e-05 | 5.035259877e-06 | 7.100501944e-08 | 7.000000000e-05 | PASS |
| 8203 | 40 | 8.288081306e-02 | 1.446160552e-04 | 1.474684292e-04 | 6.083293235e-06 | 2.905586635e-07 | 2.200000000e-04 | PASS |
| 8203 | 80 | 1.401473042e-01 | 2.930017689e-04 | 2.947159556e-04 | 5.305474593e-06 | 5.792196887e-07 | 4.200000000e-04 | PASS |
| 8203 | 160 | 1.483107053e-01 | 5.074801374e-04 | 5.271687947e-04 | 2.304180800e-05 | 1.138336054e-06 | 8.200000000e-04 | PASS |
| 8203 | 320 | 1.483107053e-01 | 6.648948937e-04 | 7.193341510e-04 | 7.493370999e-05 | 2.216078441e-06 | 1.620000000e-03 | PASS |

## Predeclared gates

- All 18 cases pass: `False`.
- Failed cases: `[(8202, 320)]`.
- Single-BF16 first exceeds the 5.0e-02 control limit at step `40`.
- Split-BF16 first exceeds its empirical envelope at step `None` (null means not observed).
- Triple-BF16 first exceeds 5.0e-06 at step `None` (null means not observed).
- FP32-vs-FP64 accumulation first exceeds 5.0e-04 at step `320` (null means not observed).
- Maximum split-FP64 relative L2: `9.999743001e-04`.
- Maximum accumulation delta: `6.512829893e-04`.
- Maximum triple-FP64 relative L2: `2.317983630e-06`.

## Falsified claim

The predeclared FP32-vs-FP64 accumulation limit was `5.0e-04`. The held-out run reached `6.512829893e-04`, first observed at step `320`. The ratio to the limit is `1.302566`. The accumulation-precision claim is therefore falsified for this workload; the threshold was not relaxed after inspection.

## Conservation and finiteness

Every case requires bitwise-equal forward losses, finite final populations and gradients, mass drift below `1.0e-09`, and momentum drift below `1.0e-11` for every backend.

## Limitations

- The envelope is empirical for this grid, relaxation time, initial-state family, and probe; it is not a general bound for other geometries or boundary conditions.
- The production CUDA-only BF16 path is not exercised. The committed reference backends emulate quantized operands and FP32/FP64 accumulation on the CPU.
- No performance or memory claim is made.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/theme_adapp_1229_2112_06_bf16_long_horizon.py --output docs/theme_adapp_1229_2112_06/theme_adapp_1229_2112_06_results.json --markdown docs/theme_adapp_1229_2112_06/README.md
PYTHONPATH=src:. pytest -q tests/test_theme_adapp_1229_2112_06_bf16_long_horizon.py
```
