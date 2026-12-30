# AD vs FD cross-validation harness for the differentiable collision paths

This harness compares autograd with an independent FP64 centred-finite-difference reference for five D3Q19 collision paths. FP32 finite differences are retained as a noise diagnostic, not as the acceptance reference.

## Gates

- Every path must keep `tau` graph-connected; inert entries fail the aggregate.
- `grad_f`: per-component scaled error `|AD-FD64| / (atol + rtol*|FD64|) <= 1`, with `atol` derived from FP64 FD roundoff and AD arithmetic roundoff.
- `grad_tau`: FP64 centred FD is step-halved and Richardson-extrapolated; the same scaled mixed criterion is used. Pure relative error is reported but is not the gate when the reference gradient is near zero.
- `validate_results` rejects non-finite, missing, duplicate, ungated, inert, inconsistent or falsely passing bundles.

## 4x4x4 results (generated from `results.json`)

| path | dtype | state AD/FD64 rel | state scaled | tau AD/FD64 rel | tau scaled | FP32 FD/FD64 tau rel |
|---|---|---:|---:|---:|---:|---:|
| mrt_eager | float64 | 2.416e-10 | 2.487e-02 | 9.148e-08 | 3.556e-03 | — |
| mrt_eager | float32 | 2.675e-07 | 5.346e-02 | 9.899e-06 | 6.595e-03 | 2.588e-01 |
| mrt_gemm | float64 | 2.383e-10 | 2.928e-02 | 4.465e-06 | 4.525e-02 | — |
| mrt_gemm | float32 | 2.678e-07 | 2.292e-02 | 6.876e-05 | 3.707e-02 | 2.022e-01 |
| cumulant_eager | float64 | 2.647e-10 | 3.409e-02 | 8.924e-06 | 2.101e-02 | — |
| cumulant_eager | float32 | 1.610e-07 | 1.181e-02 | 1.046e-06 | 7.091e-04 | 3.083e-01 |
| cumulant_gemm | float64 | 2.569e-10 | 1.393e-02 | 3.225e-07 | 1.864e-02 | — |
| cumulant_gemm | float32 | 1.980e-07 | 2.563e-02 | 2.253e-04 | 1.279e-01 | 3.107e-02 |
| gemm_bgk_step | float64 | 2.450e-10 | 4.303e-02 | 1.041e-07 | 7.900e-03 | — |
| gemm_bgk_step | float32 | 1.227e-07 | 1.383e-02 | 2.362e-05 | 1.860e-02 | 1.522e-02 |

`all_gated_pass = True` over 10 cases. The FP32 FD/FD64 column shows why FP32 FD is not a reliable reference for the small scalar `tau` gradient.

## Adversarial follow-up

The independent audit in `docs/theme-adapp-1230-1453-37/` reproduces the legacy false accept: the old `10*eps/h` bound accepted a 50% `tau`-gradient corruption on 5/5 FP32 paths. The repaired gate rejects 5/5, rejects 15/15 semantic bundle mutations, and accepts 2/2 legal controls.

## Reproduce

```bash
PYTHONPATH=src python3 examples/theme-adapp-1230-1152-55_ad_fd_harness.py --check --grid 4 4 4
PYTHONPATH=src python3 tools/theme-adapp-1230-1453-37_audit.py --check
PYTHONPATH=src python3 -m pytest tests/test_ad_fd_harness_theme_adapp_1230_1152_55.py tests/test_theme_adapp_1230_1453_37_strict_gate.py -q
```

## Status

Implementation complete, pending independent verification. No engineering acceptance is claimed by the developer.
