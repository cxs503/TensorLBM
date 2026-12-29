# Both-operand BF16-quantized VJP for the differentiable D3Q19 GEMM step

schema: `tensorlbm.bf16-vjp-both-operands/v2`

## Scope and contract

The production mixed-precision VJP requires a constant left matrix and raises as soon as the collision matrix carries a parameter, so a mixed backward cannot deliver a gradient for the relaxation time.  This probe keeps the forward product bitwise exact in FP64 and quantizes both VJP operand pairs, `dX = Q(A)^T Q(G)` and `dA = Q(G) Q(X)^T`, routing them through the existing GEMM-step matrix-product hook.  Public solver contracts are unchanged: the hook is restored after every run.

## Method

`Q_k` rounds an operand to BF16 `k` times (high part plus `k-1` residuals).  Away from BF16 underflow the elementwise error is at most `eps**k` with `eps = 2**-8`, so with FP64 accumulation the cancellation-independent normalized bound is `2 eps**k + eps**(2k)`: 7.827759e-03 for one term, 3.051781e-05 for two, 1.192093e-07 for three.  The matrix probe uses the six D3Q19 collision and transposed-VJP shapes with a differentiable left matrix and 216 columns.  The rollout uses a periodic 6x6x6 lattice, `tau = 0.9` as a 0-dim tensor, a density-modulated deterministic initial state and a fixed scalar probe.

## Preregistered acceptance and outcome

| criterion | outcome |
|---|---|
| matrix normalized bounds, both operands, all six shapes | PASS |
| FP32 vs FP64 accumulation delta <= 1e-06 | PASS |
| exact VJP vs Richardson central difference in tau <= 1e-06 | PASS |
| split-BF16 state gradient relative L2 <= 1e-03 | PASS |
| split-BF16 tau gradient relative error <= 1e-03 | FAIL |
| losses bitwise equal across backends, all gradients finite | PASS |
| production constant-left-matrix restriction reproduced | PASS |
| left-constant rollout reproduces the published numbers | PASS |

## Matrix results (differentiable left matrix)

| case | A shape | variant | left-grad normalized error | state-grad normalized error | bound |
|---|---|---|---:|---:|---:|
| moment_P | 4x19 | single_bf16_fp64 | 1.565694e-04 | 1.291967e-03 | 7.827759e-03 |
| moment_P | 4x19 | single_bf16_fp32 | 1.565690e-04 | 1.291967e-03 | 7.827759e-03 |
| moment_P | 4x19 | split_bf16_fp64 | 2.584718e-07 | 1.758976e-06 | 3.051781e-05 |
| moment_P | 4x19 | split_bf16_fp32 | 2.625198e-07 | 1.759621e-06 | 3.051781e-05 |
| moment_P | 4x19 | triple_bf16_fp64 | 3.690818e-10 | 2.573272e-09 | 1.192093e-07 |
| packed_M | 19x29 | single_bf16_fp64 | 1.532985e-04 | 5.455488e-04 | 7.827759e-03 |
| packed_M | 19x29 | single_bf16_fp32 | 1.532985e-04 | 5.455487e-04 | 7.827759e-03 |
| packed_M | 19x29 | split_bf16_fp64 | 2.481763e-07 | 7.874552e-07 | 3.051781e-05 |
| packed_M | 19x29 | split_bf16_fp32 | 2.491942e-07 | 7.874473e-07 | 3.051781e-05 |
| packed_M | 19x29 | triple_bf16_fp64 | 3.564058e-10 | 1.218829e-09 | 1.192093e-07 |
| split_linear_M | 19x4 | single_bf16_fp64 | 1.419765e-04 | 5.517406e-04 | 7.827759e-03 |
| split_linear_M | 19x4 | single_bf16_fp32 | 1.419760e-04 | 5.517406e-04 | 7.827759e-03 |
| split_linear_M | 19x4 | split_bf16_fp64 | 2.493255e-07 | 8.341819e-07 | 3.051781e-05 |
| split_linear_M | 19x4 | split_bf16_fp32 | 2.493767e-07 | 8.353727e-07 | 3.051781e-05 |
| split_linear_M | 19x4 | triple_bf16_fp64 | 3.528234e-10 | 1.265937e-09 | 1.192093e-07 |
| split_quadratic_M | 19x6 | single_bf16_fp64 | 1.472557e-04 | 5.775503e-04 | 7.827759e-03 |
| split_quadratic_M | 19x6 | single_bf16_fp32 | 1.472555e-04 | 5.775503e-04 | 7.827759e-03 |
| split_quadratic_M | 19x6 | split_bf16_fp64 | 2.408016e-07 | 8.729566e-07 | 3.051781e-05 |
| split_quadratic_M | 19x6 | split_bf16_fp32 | 2.389336e-07 | 8.738944e-07 | 3.051781e-05 |
| split_quadratic_M | 19x6 | triple_bf16_fp64 | 3.342814e-10 | 1.230703e-09 | 1.192093e-07 |
| moment_VJP_AT | 19x4 | single_bf16_fp64 | 1.486970e-04 | 5.625699e-04 | 7.827759e-03 |
| moment_VJP_AT | 19x4 | single_bf16_fp32 | 1.486977e-04 | 5.625701e-04 | 7.827759e-03 |
| moment_VJP_AT | 19x4 | split_bf16_fp64 | 2.339769e-07 | 8.391090e-07 | 3.051781e-05 |
| moment_VJP_AT | 19x4 | split_bf16_fp32 | 2.327028e-07 | 8.399292e-07 | 3.051781e-05 |
| moment_VJP_AT | 19x4 | triple_bf16_fp64 | 3.457933e-10 | 1.117818e-09 | 1.192093e-07 |
| packed_VJP_MT | 29x19 | single_bf16_fp64 | 1.540038e-04 | 4.440783e-04 | 7.827759e-03 |
| packed_VJP_MT | 29x19 | single_bf16_fp32 | 1.540042e-04 | 4.440781e-04 | 7.827759e-03 |
| packed_VJP_MT | 29x19 | split_bf16_fp64 | 2.457607e-07 | 6.696492e-07 | 3.051781e-05 |
| packed_VJP_MT | 29x19 | split_bf16_fp32 | 2.467120e-07 | 6.704980e-07 | 3.051781e-05 |
| packed_VJP_MT | 29x19 | triple_bf16_fp64 | 3.643304e-10 | 9.373066e-10 | 1.192093e-07 |

All six forward products are bitwise equal to the FP64 reference and every normalized error satisfies its analytic bound.

## Parameter rollout results

| steps | variant | state-grad relative L2 | tau-grad relative error |
|---:|---|---:|---:|
| 1 | single_bf16_fp64 | 2.985049e-03 | 4.217640e+00 |
| 1 | split_bf16_fp64 | 5.329455e-06 | 1.109570e-02 |
| 1 | split_bf16_fp32 | 5.348637e-06 | 1.150443e-02 |
| 1 | triple_bf16_fp64 | 9.412538e-09 | 1.262770e-05 |
| 1 | split_bf16_fp64_state_only | 5.329455e-06 | 0.000000e+00 |
| 1 | split_bf16_fp64_left_only | 0.000000e+00 | 1.109570e-02 |
| 10 | single_bf16_fp64 | 2.080572e-02 | 6.614431e+00 |
| 10 | split_bf16_fp64 | 3.792928e-05 | 5.667742e-03 |
| 10 | split_bf16_fp32 | 3.744037e-05 | 5.019625e-03 |
| 10 | triple_bf16_fp64 | 7.060470e-08 | 1.697516e-05 |
| 10 | split_bf16_fp64_state_only | 3.792928e-05 | 1.265753e-06 |
| 10 | split_bf16_fp64_left_only | 0.000000e+00 | 1.098119e-02 |
| 40 | single_bf16_fp64 | 8.208505e-02 | 1.039336e+01 |
| 40 | split_bf16_fp64 | 1.425452e-04 | 2.545390e-02 |
| 40 | split_bf16_fp32 | 1.435545e-04 | 2.320101e-02 |
| 40 | triple_bf16_fp64 | 2.894125e-07 | 1.952615e-05 |
| 40 | split_bf16_fp64_state_only | 1.425452e-04 | 6.576799e-05 |
| 40 | split_bf16_fp64_left_only | 0.000000e+00 | 3.705543e-02 |

**Retained negative result.**  At 40 steps the split-BF16 state gradient is 1.425452e-04 (within the preregistered limit) but the tau gradient is 2.545390e-02, far above the preregistered 1e-03.  Single BF16 is worse still: the tau gradient at 40 steps is off by 1.039336e+01 in relative terms, i.e. the quantized parameter gradient carries no usable information.

## Attribution of the parameter error

| steps | both operands quantized | only the state VJP quantized | only the left-matrix VJP quantized |
|---:|---:|---:|---:|
| 1 | 1.109570e-02 | 0.000000e+00 | 1.109570e-02 |
| 10 | 5.667742e-03 | 1.265753e-06 | 1.098119e-02 |
| 40 | 2.545390e-02 | 6.576799e-05 | 3.705543e-02 |

Quantizing only the state VJP leaves the parameter gradient essentially untouched, while quantizing only the left-matrix VJP reproduces the full error: the parameter gradient is lost in the product `dA = Q(G) Q(X)^T`, not in the state recursion.

## Recovery with a third BF16 term (post-hoc extension)

A three-term quantizer brings the tau gradient to 1.952615e-05 at 40 steps and the state gradient to 2.894125e-07, both inside the preregistered limit.  This extension was added after the preregistered criterion failed and is reported as an observation, not as a preregistered acceptance.

## Exact-VJP cross-check against a Richardson central difference in tau

- exact VJP: 1.035585039576e-03; Richardson: 1.035585100044e-03; relative error 5.839e-08 (limit 1.0e-06, steps 40, h = 1e-03)

## Left-constant reproduction of the published rollout numbers

- single_bf16_fp64: measured 8.326860764e-02, published 8.326860764e-02, relative delta 2.428e-11 (tolerance 1e-09)
- split_bf16_fp64: measured 1.426656470e-04, published 1.426656470e-04, relative delta 1.051e-10 (tolerance 1e-09)

## Single-step cancellation probe

- non-equilibrium ratio of the initial state: 1.170453e-03
- left-matrix gradient relative error: 6.017619e-06
- projection cosine onto dM/dtau: -2.044718e-01
- tau-gradient relative error measured: 1.109570e-02; random-direction estimate: 1.253763e-06
- measured amplification over the left-matrix gradient error: 1.843869e+03 (inverse non-equilibrium ratio 8.543702e+02)

`dM/dtau` annihilates the equilibrium part of the state, so the parameter gradient only sees the non-equilibrium component while the quantization error of the left-matrix gradient is scaled by the full operand magnitude.  The measured amplification is of the order of the inverse non-equilibrium ratio, and the isotropic random-direction estimate underestimates the error by orders of magnitude: the quantization error of `dA` is aligned with the parameter direction rather than isotropically distributed.

## Production limitation

- `mixed_mm` with a differentiable left matrix: ValueError (mixed VJP requires constant FP64 matrix and FP64 state)
- GEMM step with a tensor tau and a mixed backward: ValueError

## Limitations

- The BF16 operations are emulated by explicit quantization on a CPU-only runner; no accelerator throughput or hardware numerical behaviour is claimed.
- The rollout is a small periodic numerical probe, not a validated flow case or a grid-convergence study.
- The backward pass is first-order only: a double backward through the quantized product raises instead of returning a wrong second derivative.
- The three-term quantizer needs three BF16 roundings per operand and was only measured with FP64 accumulation.
- Independent review is pending.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1727_26_bf16_vjp_both_operands.py \
  --shape 6 6 6 --steps 40 \
  --output docs/theme_adapp_1229_1727_26/theme_adapp_1229_1727_26_results.json \
  --markdown docs/theme_adapp_1229_1727_26/README.md
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1727_26_bf16_vjp_both_operands.py
```

The tool exits with status 1 while the preregistered parameter-gradient criterion is not met (gates_pass: True, all_pass: False).
