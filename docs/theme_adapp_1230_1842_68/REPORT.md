DONE — implementation complete, pending independent verification — 14/14 rejected, 10/10 unchanged

# Differentiable GEMM fluid-weight tensor contract

## 1. Case introduction

The differentiable D3Q19 GEMM step is used by the SUBOFF automatic-differentiation chain to map a signed-distance geometry into a soft solid.  The fluid weight is geometry data: complex, boolean, integer, sparse, non-tensor, or wrong-shaped values must not be silently coerced into a plausible field.  The pre-fix code cast the weight to the state dtype/device before checking its tensor contract.  This probe uses a 19x2x3x4 population state, `tau=0.9`, and no physical flow claim; it is a solver input-contract and gradient study serving `infra-for:suboff`.

## 2. Method

1. Capture the unmodified behaviour for 14 invalid and 10 valid cases in `pre_fix_results.json`.
2. Add metadata validation before the dtype/device cast for both direct weights and `SoftGeometry.fluid_weight` outputs: tensor type, real floating dtype, dense strided layout, and exact `(nz, ny, nx)` shape.
3. Re-run the same probe and bind every valid output and the FP64 weight gradient to the pre-fix SHA-256.
4. Cross-check the FP64 weight gradient against an elementwise central finite difference with `eps=1e-06` and predeclared relative-L2 limit `1e-06`.
5. Run the new regression file together with the existing fluid-weight, population, hard-mask, mask-layout, and step-equivalence contracts, plus selected production-style SUBOFF AD tests.

## 3. Results

| Metric | Pre-fix | Post-fix | Criterion |
|---|---:|---:|---:|
| Silent invalid accepts | 8/14 | 0/14 | 0/14 |
| Controlled `TypeError`/`ValueError` rejections | 0/14 | 14/14 | 14/14 |
| Valid outputs bitwise equal to baseline | n/a | 10/10 | 10/10 |
| FP64 AD/FD relative L2 error | 2.368055255793e-07 | 2.368055255793e-07 | <= 1.0e-06 |
| FP64 AD/FD max absolute difference | n/a | 9.925298360969e-10 | diagnostic |
| New + related contract/equivalence tests | n/a | 198 passed | 0 failed, 0 skipped |
| Selected SUBOFF AD tests | n/a | 8 passed | 0 failed, 0 skipped |

### Invalid-input evidence

| Case | Pre-fix result | Post-fix exception | Warnings |
|---|---|---|---:|
| direct_complex64 | accepted | ValueError | 0 |
| direct_complex128 | accepted | ValueError | 0 |
| direct_bool | accepted | ValueError | 0 |
| direct_int64 | accepted | ValueError | 0 |
| direct_sparse_coo | NotImplementedError | ValueError | 0 |
| direct_wrong_z | accepted | ValueError | 0 |
| direct_wrong_y | accepted | ValueError | 0 |
| direct_wrong_x | accepted | ValueError | 0 |
| direct_list | AttributeError | TypeError | 0 |
| direct_python_float | AttributeError | TypeError | 0 |
| soft_complex128 | RuntimeError | ValueError | 0 |
| soft_bool | RuntimeError | ValueError | 0 |
| soft_sparse_coo | NotImplementedError | ValueError | 0 |
| soft_wrong_z | accepted | ValueError | 0 |

### Valid-control evidence

| Case | State dtype | Output dtype | Bitwise equal to pre-fix |
|---|---|---|---:|
| valid_f64 | float64 | float64 | True |
| valid_f32 | float32 | float32 | True |
| valid_f16_weight | float64 | float64 | True |
| valid_bf16_weight | float64 | float64 | True |
| valid_cross_f64_to_f32 | float32 | float32 | True |
| valid_cross_f32_to_f64 | float64 | float64 | True |
| valid_noncontig_f64 | float64 | float64 | True |
| valid_noncontig_f32 | float64 | float64 | True |
| valid_soft_f64 | float64 | float64 | True |
| valid_soft_f32 | float32 | float32 | True |

## 4. Figure

No physical field is computed in this input-contract study, so a field contour and an analytical/reference curve are not applicable.  The progress report embeds a contract-summary figure generated from `results.json`; the machine-readable source remains the JSON files in this directory.

## 5. Notes and limitations

- The material defect was silent coercion: complex weights lost their imaginary part, boolean/integer weights were treated as 0/1 soft geometry, and all-ones wrong-shaped weights produced an empty band and an identity solid.
- Sparse and non-tensor inputs already failed, but through uncontrolled backend/attribute exceptions; they now fail through the declared `TypeError`/`ValueError` contract without warnings.
- The fix is metadata-only.  All 10 valid controls, including FP16/BF16 weights, cross-dtype casts, non-contiguous tensors, and soft outputs, retain their pre-fix output SHA-256; the FP64 gradient SHA-256 is also unchanged.
- The full repository suite, large-scale SUBOFF runs, GPU execution, and physical drag accuracy were not run.  No remote compute was used.
- This work does not replace professional review or statutory sign-off for ship-related engineering.

## 6. Error judgment and disposition

There is no physical reference for this solver-contract study.  Against the independent elementwise finite-difference reference, the FP64 AD/FD relative L2 error is 2.368055255793e-07, which is 0.000023681% and therefore **<3%**.  Valid forward outputs have zero bit differences from the pre-fix baseline.  These facts support implementation correctness only; they do not establish SUBOFF engineering accuracy or maturity.

Severity-ranked findings: the eight pre-fix silent accepts were a blocking correctness/evidence-integrity defect and are fixed; uncontrolled exception types were a non-blocking API-contract defect and are fixed; full-suite and independent-model verification remain not run.  Disposition: implementation complete, pending independent verification.  Completion level: container micro-test measured; engineering acceptance not claimed.
