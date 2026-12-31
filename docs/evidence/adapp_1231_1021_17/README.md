# Multi-step GEMM-vs-eager gradient equivalence (MRT / cumulant) — evidence

Task: theme-adapp-1231-1021-17 (AD_APP, T03 extension). Extends the single-step, tau-only
equivalence of m37330 (T03) to the two axes the production AD shape-optimisation chain uses:
a **20-step rollout** and the **gradient w.r.t. the initial population f0** (the main path of
the shape/parameter gradient).

## Setup
- D3Q19, 8x8x8 grid, float64, tau=0.9, seed=42, non-equilibrium IC (perturbed equilibrium).
- Chains: `tensorlbm.gemm_step.differentiable_step_gemm` (GEMM form) vs
  `tensorlbm.autograd_path.differentiable_step` (eager form), same f0 value, same tau value.
- Loss: `sum(f_T**2)` on the final population after 20 steps.
- Metrics: `rel_err_tau` = |g_tau_gemm - g_tau_eager| / max(|g_tau_eager|, 1e-30);
  `rel_err_f0` = ||g_f0_gemm - g_f0_eager||_2 / max(||g_f0_eager||_2, 1e-30).
- Contract: both <= 1e-6 (hard-coded in the test, same as T03).

## Results (from gemm_eager_multistep_grad_evidence.json, program-generated)
| collision | rel_err_tau | rel_err_f0 | pass |
|---|---|---|---|
| bgk (control) | 6.411e-10 | 2.246e-15 | yes |
| mrt | 9.387e-15 | 5.590e-15 | yes |
| cumulant | 0.000e+00 | 0.000e+00 | yes |

## Reading
- All six comparisons (3 operators x {dL/dtau, dL/df0}) are within the 1e-6 contract by at
  least 4 orders of magnitude.
- The bgk control shows the expected multi-step accumulation: 6.4e-10 over 20 steps vs
  3.9e-13 for the single-step T03 measurement (~1.6e3x drift growth, still 6 orders below
  the tolerance). MRT/cumulant show no measurable drift at this scale.
- Negative control in the test: running the GEMM chain at tau+1e-3 turns the tau comparison
  red (rel_err > 1e-6), so the harness has detection power.

## Reproduce
    PYTHONPATH=src python -m pytest tests/test_theme_adapp_1231_1021_17_gemm_multistep_grad.py -v

## Status
Implementation complete, pending independent verification. Conclusion is a deviation
statement (max rel_err 6.4e-10 vs 1e-6 contract), not an engineering-acceptance claim.

The [Benchmark manifest](../../../benchmarks/gemm_collision_gradient_parity/benchmark_case.json)
links the original one-step and 20-step evidence with the
[native CPU replay](../../../benchmarks/gemm_collision_gradient_parity/replays/2026-12-31-native-cpu.json).
