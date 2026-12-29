# Distributed split-BF16 AD consistency probe

Task key: `theme_adapp_1229_1943_39`

## Scope

Real gloo subprocesses run the sharded differentiable SUBOFF step at L=12 for two steps. The forward pass is FP64. The split-BF16 reference uses two BF16 terms for matrix VJPs and intermediate gradients with FP64 accumulation. This is a numerical consistency probe, not a physical-flow or hardware-throughput validation.

## Results

| World size | Variant | Max scalar rel. error | Gradient rel. L2 | Forward bitwise | Finite | Halo calls |
|---:|---|---:|---:|:---:|:---:|---:|
| 1 | reference | 0.000e+00 | 0.000e+00 | True | True | 0 |
| 1 | single_split | 0.000e+00 | 0.000e+00 | True | True | 0 |
| 2 | plain | 1.263e-15 | 1.425e-15 | False | True | 6 |
| 2 | split_bf16 | 1.263e-15 | 2.510e-06 | False | True | 6 |
| 3 | plain | 2.199e-16 | 3.579e-16 | False | True | 6 |
| 3 | split_bf16 | 2.199e-16 | 5.580e-06 | False | True | 6 |

| World size | Split vs plain forward bitwise | Split vs single-split gradient rel. L2 | Strict 1e-12 roundoff gate |
|---:|:---:|---:|:---:|
| 2 | True | 2.791e-06 | False |
| 3 | True | 5.837e-06 | False |

The split-BF16 forward is bitwise equal to the plain FP64 forward at the same world size. Distributed split-BF16 gradients are also compared with the single-process split-BF16 control so that reduction-order effects are separated from quantization error. The stricter 1e-12 roundoff gate is recorded as a diagnostic: it is not met because quantization and reduction do not commute, while the predeclared 5e-3 accuracy gate passes.

## Negative control

Multiplying every reference gradient by 1.01 gives relative L2 `1.000e-02`, above the predeclared `5.000e-03` limit; the verifier rejects this mutation.

## Verdict

PASS for the predeclared numerical consistency gates. Independent review is pending.

## Limitations

- Two steps and one geometry are covered; no long-rollout stability claim is made.
- Seven geometry entries are compared; parameters absent from this small geometry remain None in every run.
- The BF16 path is a CPU numerical reference, not a device-kernel or throughput claim.
- No experimental or grid-converged physical validation is claimed.
