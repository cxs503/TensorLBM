# BF16 VJP with FP64 accumulation: error bounds and 40-step stability

## Scope and contract

This probe evaluates first-order automatic differentiation for the D3Q19 GEMM collision chain. The forward pass remains bitwise FP64. The backward pass rounds both VJP operands to BF16 and accumulates their products in FP64. A split-BF16 quantizer (BF16 high part plus BF16 residual) is compared with single BF16. The implementation is a deterministic CPU numerical reference, not a hardware performance claim.

Public solver contracts are unchanged: the probe temporarily routes the existing GEMM-step matrix-product hook and restores it after each run.

## Method

For `D = A.T @ G`, BF16 round-to-nearest has relative elementwise error at most `eps = 2^-8` away from underflow. The cancellation-independent normalized bounds are:

- single BF16: `2*eps + eps^2 = 0.00782775878906`;
- split BF16: `2*eps^2 + eps^4 = 3.05178109556e-05`.

Matrix cases use the actual D3Q19 moment, packed-collision, split-collision and transposed-VJP shapes. The rollout uses a periodic `6 x 6 x 6` lattice, `tau = 0.9`, 40 steps, a deterministic off-equilibrium initial state and a fixed scalar probe. Gradients are with respect to the initial populations. Mass and global momentum are tracked as forward invariants.

## Matrix results

| case | A shape | single BF16 normalized error | split BF16 normalized error | max accumulation delta | pass |
|---|---:|---:|---:|---:|:---:|
| moment_P | 4x19 | 1.333212e-03 | 1.763397e-06 | 2.129827e-08 | yes |
| packed_M | 19x29 | 5.452601e-04 | 7.984201e-07 | 1.842425e-08 | yes |
| split_linear_M | 19x4 | 5.552031e-04 | 8.057192e-07 | 1.961663e-08 | yes |
| split_quadratic_M | 19x6 | 5.808519e-04 | 8.838365e-07 | 1.613533e-08 | yes |
| moment_VJP_AT | 19x4 | 6.022294e-04 | 8.247278e-07 | 1.679688e-08 | yes |
| packed_VJP_MT | 29x19 | 4.477140e-04 | 6.574986e-07 | 1.865860e-08 | yes |

All six forward results are bitwise equal to the FP64 reference. All single-BF16 and split-BF16 matrix VJPs satisfy their analytic normalized bounds. The FP32-versus-FP64 accumulation control is evaluated on the same quantized operands and satisfies the preregistered `1e-6` normalized matrix threshold.

## Rollout results

| steps | single BF16 relative L2 | split BF16/FP64 relative L2 | split FP32-vs-FP64 accumulation relative L2 | mass drift | momentum drift | pass |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 2.985615876e-03 | 5.376640405e-06 | 4.076639890e-07 | 2.842e-14 | 3.662e-15 | yes |
| 5 | 9.946388551e-03 | 1.794380157e-05 | 4.281570498e-06 | 1.421e-13 | 6.024e-15 | yes |
| 10 | 1.991366571e-02 | 3.505793676e-05 | 4.330481538e-06 | 2.842e-13 | 6.024e-15 | yes |
| 20 | 4.131921795e-02 | 7.138278335e-05 | 4.719166584e-06 | 4.832e-13 | 8.565e-15 | yes |
| 40 | 8.326860764e-02 | 1.426656470e-04 | 6.398895309e-06 | 9.663e-13 | 1.787e-14 | yes |

## Acceptance and negative result

- Matrix normalized bounds: **PASS** for all six shapes and both quantizers.
- Split-BF16/FP64 rollout gradient relative L2 at 40 steps: **1.426656470e-04 <= 0.05**.
- Single-BF16 rollout gradient relative L2 at 40 steps: **8.326860764e-02 > 0.05**. This is a retained negative result: single BF16 does not meet the preregistered long-rollout limit, while split BF16 does.
- FP32/FP64 accumulation difference on quantized matrix operands: **PASS** at the normalized `1e-6` level. For the composite 40-step gradient, the split-BF16 FP32-vs-FP64 relative L2 difference is **6.398895309e-06**; this diagnostic is reported separately and is not represented as satisfying the matrix threshold.
- All rollout losses are bitwise equal across backward paths; all gradients and final states are finite.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1559_63_bf16_vjp.py \
  --shape 6 6 6 --steps 40 \
  --output docs/theme_adapp_1229_1559_63/theme_adapp_1229_1559_63_results.json
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1559_63_bf16_vjp.py
```

## Limitations

- The BF16 operations are emulated by explicit quantization on a CPU runner; no accelerator throughput or hardware numerical behavior is claimed.
- The rollout is a small periodic numerical stability probe, not a physically validated flow case or a grid-convergence study.
- Only gradients with respect to the initial populations are tested. The left GEMM operands are constant, matching the existing mixed-VJP contract.
- The split-BF16 result uses two BF16 quantizations per operand and FP64 accumulation; it is not a single-BF16 hardware kernel.
- Independent review is pending.
