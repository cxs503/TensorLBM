# GEMM collision finite-rate contract audit

## Scope and reference qualification

This change is limited to the solver-local D3Q19 GEMM MRT/TRT rate contract. The comparison reference is the in-repository eager implementation (`collide_mrt3d` / `trt_relax`), not an experiment or an engineering acceptance dataset. The audit therefore supports implementation consistency only; it does not establish SUBOFF engineering accuracy or independent acceptance.

## Method

A deterministic `19 x 2 x 2 x 2` population field exercises 24 predeclared invalid-rate cases and 24 valid FP32/FP64 controls. Invalid cases cover Python and scalar-tensor `tau`, `tau_plus`, and `lambda_trt` values including non-finite and non-physical rates. Valid cases record output SHA-256 fingerprints, eager-path maximum relative error, and weighted-gradient maximum relative error. The post-change run is compared against the pre-change fingerprints.

## Results

| Quantity | Before | After |
|---|---:|---:|
| Invalid inputs accepted | 15/24 | 0/24 |
| Invalid inputs raising `ValueError` | 8/24 | 24/24 |
| Invalid inputs leaking another error type | 1 | 0 |
| Valid outputs bitwise-equal to baseline | n/a | 24/24 |
| Max eager error, FP32 | 1.828e-07 | 1.828e-07 |
| Max eager error, FP64 | 4.206e-16 | 4.206e-16 |
| Max gradient error, FP32 | 3.843e-07 | 3.843e-07 |
| Max gradient error, FP64 | 9.585e-16 | 9.585e-16 |

The valid-control eager/gradient deviations are below the predeclared `2e-6` FP32 and `2e-13` FP64 implementation-consistency tolerances, and hence below 3%. This statement is only about the in-repository eager reference; no experimental reference is claimed.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1903-84_gemm_finite_rate_audit.py \
  --out docs/theme-siteadapt-1230-1903-84/after.json \
  --baseline docs/theme-siteadapt-1230-1903-84/before.json --check
PYTHONPATH=src:. pytest -q \
  tests/test_theme_siteadapt_1230_1903_84_gemm_finite_rate_contract.py \
  tests/test_common_bgk_gemm.py tests/test_common_fused_bgk_gemm.py \
  tests/test_common_mixed_gemm.py tests/test_common_rlbm_gemm.py \
  tests/test_common_split_gemm.py tests/test_common_trt_gemm.py \
  tests/test_conservative_mixed_gemm.py
```

## Limitations

- No remote computation or production SUBOFF run was performed.
- The audit does not replace independent model-family verification or professional review.
- No field map is included because this is a scalar input-contract and backend-consistency task, not a flow-field validation case.

## Source identity

- Before `gemm_collision.py` SHA-256: `f8f0ffb4f2076f4808b09bc29a522de019324ca566dc1a8dc393d8ad5e7101ab`
- After `gemm_collision.py` SHA-256: `fac997a50ed901f1acaafd2cf72ac2371d92166ad53fb625e7a19bad5c2a1c8a`
