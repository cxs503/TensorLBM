# T04 unified AD/FD cross-validation harness

## 1. Case introduction

This numerical-methods study asks whether reverse-mode autograd and central finite differences agree for the same discrete TensorLBM objectives in FP64 and FP32.  Six real objectives are evaluated on tiny deterministic inputs: three GEMM collision paths (BGK, MRT, cumulant), the eager BGK path, an eager Zou/He inlet, and a broadcastable wall-law field.  The goal is not a physical drag prediction; it is to separate gradient implementation error from FP32 forward-rounding and finite-difference cancellation.

| item | value |
|---|---|
| D3Q19 grid `(nz, ny, nx)` | (2, 3, 4) |
| rollout steps | 2 |
| fixed relaxation time for rate cases | 0.8 |
| seed | 20261229 |
| FP64 central step | 1e-05 |
| FP32 central step | 2e-03 |
| methods | fd64, fd32, adjoint64, adjoint32 |
| runtime | Python 3.11.6, torch 2.7.1, cpu, 1 thread |

The six scalar parameters are GEMM BGK `tau`, GEMM MRT `s_e`, GEMM cumulant `omega_even`, eager BGK `tau`, eager Zou/He inlet `ux`, and wall-law `kappa`.

## 2. Method

Each objective is a scalar function of one scalar parameter.  `adjoint64` and `adjoint32` use reverse-mode autograd in the named precision.  `fd64` and `fd32` use central differences of the identical discrete objective under `no_grad`.  The harness rejects unknown methods, non-scalar or non-finite losses, silent dtype promotion, detached objectives, non-finite gradients, vacuous zero reference gradients, and finite-difference steps that cross a parameter bound.

The predeclared FP64 correctness gate is `rel(AD64, FD64) <= 1e-5`.  The original pilot hypothesis `rel(AD32, AD64) <= 1e-3` is retained as a diagnostic and is not silently removed.  The FP32 correctness gate compares `AD32` with `FD32` on the same FP32 discrete objective.  Its tolerance is

`max(1e-3, 16 * eps32 * (|f(x+h)| + |f(x-h)|) / (2*h*max(|AD32|, |FD32|))) + 1e-3`.

The FP32 gradient scale in the denominator is essential: `AD64` differentiates a differently rounded FP64 objective, so it is not the correct scale for FP32 finite-difference cancellation.

A pilot using the original `AD32/AD64` correctness hypothesis passed only 1/6 cases.  The final evidence therefore reports that hypothesis as falsified while separately reporting the valid same-objective FP32 pair gate.

## 3. Calculation results

The per-case error table is generated directly from `results.json`.

| case | FP64 AD/FD rel | FP32 AD/FD rel | FP32 AD/AD64 rel | FP32 FD tolerance | FP32 pair gate |
|---|---:|---:|---:|---:|---|
| gemm_bgk_tau | 9.894e-10 | 2.766e-02 | 9.615e-01 | 1.813e-01 | PASS |
| gemm_mrt_s_e | 1.299e-08 | 1.747e-02 | 5.683e+00 | 1.934e-01 | PASS |
| gemm_cumulant_omega_even | 3.928e-10 | 4.280e-03 | 1.092e+00 | 1.167e-01 | PASS |
| eager_bgk_tau | 1.280e-09 | 2.543e-03 | 9.615e-01 | 1.864e-01 | PASS |
| eager_zouhe_inlet_ux | 5.785e-11 | 3.137e-05 | 1.143e+00 | 1.187e-03 | PASS |
| wall_field_log_kappa | 4.969e-12 | 2.637e-06 | 1.490e-08 | 1.000e-03 | PASS |

Summary:

- FP64 gate: 6/6.
- Predeclared `AD32/AD64 <= 1e-3` hypothesis: 1/6 — falsified.
- FP32 same-objective AD/FD envelope: 6/6.
- Naive FP32 `1e-6` failures: 6/6; all 6 are explained by the predeclared roundoff envelope.
- Maximum FP64 AD/FD relative error: 1.299e-08.
- Maximum FP32 AD/FD relative error: 2.766e-02.
- Maximum FP32 AD/AD64 relative error: 5.683e+00.

## 4. Figure

![Relative gradient errors for six objectives](ad_fd_errors.png)

The bars compare four relative-error measures on a logarithmic scale.  A flow-field cloud is not applicable because this task audits scalar gradient contracts rather than predicting a physical field.

## 5. Notes and limitations

- The FP32 forward objective is not the same rounded discrete function as the FP64 objective.  A large `AD32/AD64` difference is therefore not, by itself, evidence of a wrong adjoint.
- The roundoff factor 16 and the 1e-3 floor were fixed before the final evidence run.  They are a numerical screening criterion, not a universal bound for arbitrary reductions or architectures.
- The six objectives are deliberately tiny.  The study does not claim production-scale performance, distributed AD support, or physical validation against experiments.
- The signed fixed-probe loss can involve cancellation; that is useful for exposing the failure of a naive FP32 tolerance, but it also makes the FP32 roundoff envelope visibly necessary.
- No remote accelerator or multi-node job was used.

## 6. Error judgment

- FP64 AD versus central FD: maximum relative error 1.299e-08 (1.299e-06%) — **<3%, yes**.
- FP32 AD versus FP32 central FD on the same objective: maximum relative error 2.766e-02 (2.766%) — **<3%, yes**, and within the predeclared envelope in 6/6 cases.
- FP32 AD versus FP64 AD: maximum relative error 5.683e+00 (568.3%) — **<3%, no**; this falsifies the original cross-precision hypothesis in 5/6 cases and is attributed to FP32 forward rounding, not accepted as gradient correctness evidence.
- A physical-error `<3%` statement is not applicable because there is no experimental or analytical physical reference in this numerical audit.

## 7. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/theme-adapp-1229-2159-47_ad_fd_xval.py \
  --output docs/theme-adapp-1229-2159-47/results.json \
  --markdown docs/theme-adapp-1229-2159-47/results.table.md \
  --figure docs/theme-adapp-1229-2159-47/ad_fd_errors.png
PYTHONPATH=$PWD/src python3 tools/theme-adapp-1229-2159-47_ad_fd_xval.py \
  --check --output docs/theme-adapp-1229-2159-47/results.json
PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme-adapp-1229-2159-47_ad_fd_xval.py
```

The evidence generator exited 0, the evidence checker exited 0, and pytest reported 22 passed, 0 failed, 0 skipped.  Independent review is pending.
