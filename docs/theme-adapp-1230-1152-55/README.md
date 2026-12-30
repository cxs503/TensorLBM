# AD vs FD cross-validation harness for the differentiable collision paths (AD_APP T04)

task_key: `theme-adapp-1230-1152-55` · scenario: `infra-for:suboff` · serves: `pending-card`
(SUBOFF geometry-optimisation confirmation runs: gradient-reliability metric of the
differentiable chain — predeclared AD-vs-FD gates for the five collision paths used by
the SUBOFF shape-optimisation chain).

## What this is

A unified AD-vs-FD cross-validation harness. For each of five differentiable paths on a
4x4x4 D3Q19 box (seed 20261230, tau=0.8),
the gradient of `L = sum(f_col * probe)` is computed two ways — autograd (AD) and centred
finite differences (FD, full component sweep for `f`, two-sided for `tau`) — in FP64
(h=1e-06) and FP32 (h=1e-03):

| path | kernel |
|---|---|
| mrt_eager | `tensorlbm.solver3d.collide_mrt3d` |
| mrt_gemm | `tensorlbm.gemm_collision.collide_mrt_gemm` |
| cumulant_eager | `tensorlbm.cumulant.collide_cumulant_d3q19` |
| cumulant_gemm | `tensorlbm.gemm_collision.collide_cumulant_gemm` |
| gemm_bgk_step | `tensorlbm.gemm_step.differentiable_step_gemm` (collision="bgk") |

## Predeclared gates (not tuned to results)

* `grad_f` (1216 components, max|FD| = O(1)): max relative error <= 1e-06 (FP64) / 1e-03 (FP32).
* `grad_tau` (scalar, magnitude ~1e-3): mixed criterion `|AD-FD| <= atol + rtol*|FD|` with
  `atol = 10*eps/h` (FD rounding floor x10, computed in the harness from first principles)
  and `rtol = 1e-06` (FP64) / `1e-03` (FP32).
  A pure relative gate is unsatisfiable by any correct implementation at this gradient
  magnitude (FD's own absolute floor is eps/h); the mixed criterion is the field standard
  (PyTorch gradcheck). Pure relative errors are still reported below.

## Results (from results.json, zero hand-copied numbers)

| path | dtype | grad_f max rel err | f pass | grad_tau max rel err | grad_tau abs diff | atol | tau inert | tau pass |
|---|---|---|---|---|---|---|---|---|
| mrt_eager | float64 | 2.416e-10 | True | 2.046e-07 | 2.046e-10 | 2.2e-09 | False | True |
| mrt_eager | float32 | 1.622e-04 | True | 6.743e-02 | 2.773e-04 | 1.2e-03 | False | True |
| mrt_gemm | float64 | 2.383e-10 | True | 2.125e-06 | 5.379e-10 | 2.2e-09 | False | True |
| mrt_gemm | float32 | 1.612e-04 | True | 5.739e-02 | 1.368e-04 | 1.2e-03 | False | True |
| cumulant_eager | float64 | 2.647e-10 | True | 3.847e-06 | 2.243e-10 | 2.2e-09 | False | True |
| cumulant_eager | float32 | 1.581e-04 | True | 3.179e-02 | 1.326e-04 | 1.2e-03 | False | True |
| cumulant_gemm | float64 | 2.569e-10 | True | 3.225e-07 | 4.888e-10 | 2.2e-09 | False | True |
| cumulant_gemm | float32 | 1.610e-04 | True | 1.434e-01 | 3.162e-04 | 1.2e-03 | False | True |
| gemm_bgk_step | float64 | 2.450e-10 | True | 4.716e-07 | 9.701e-10 | 2.2e-09 | False | True |
| gemm_bgk_step | float32 | 2.166e-04 | True | 3.028e-02 | 2.093e-04 | 1.2e-03 | False | True |

`all_gated_pass = True` — 10/10 cases pass.

Key numbers:
* grad_f FP64: max over paths 2.647e-10 (gate 1e-06)
* grad_f FP32: max over paths 2.166e-04 (gate 1e-03)
* grad_tau FP64: max abs diff 9.701e-10 vs atol 2.2e-09
* grad_tau FP32: max abs diff 3.162e-04 vs atol 1.2e-03

## Defect found and fixed by this harness

`collide_mrt_gemm` built its relaxation-rate vector with `torch.tensor([...s_nu...])`,
which materialises the 0-dim tensor `s_nu = 1/tau` as a plain number: the forward pass
depended on tau (FD gradient non-zero) but the AD gradient was exactly zero — a silent
break of the documented differentiability. Fixed locally in
`src/tensorlbm/gemm_collision.py` (rate vector via `torch.as_tensor` + `torch.stack`,
which keeps tensor rates on the autograd graph). After the fix, mrt_gemm's tau gradient
is graph-connected and passes both gates (FP64 rel 2.13e-06,
FP32 abs diff 1.37e-04 <= atol).
The pytest suite asserts no path is inert, so this is a regression guard.

## Reproduce

    PYTHONPATH=src python3 examples/theme-adapp-1230-1152-55_ad_fd_harness.py
    PYTHONPATH=src python3 -m pytest tests/test_ad_fd_harness_theme_adapp_1230_1152_55.py -q

## Status

Implementation complete, pending independent verification. Deviation statement: AD and FD
agree within the predeclared gates on all five paths in both precisions; no engineering
acceptance is claimed by the developer (per the maturation protocol, engineering
acceptance belongs to an independent verification ticket).
