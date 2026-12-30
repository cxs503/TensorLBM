# Full-rate MRT GEMM second-order AD evidence

DONE — implementation complete, pending independent verification — 12/12 full-rate MRT HVP gates; 12/12 legacy controls detected

## 1. Case introduction

The D3Q19 MRT GEMM collision has five independent rate controls: `tau` (and therefore `s_nu`), `s_e`, `s_eps`, `s_q`, and `s_pi`. A repaired ordering defect previously placed `s_pi`, conserved rates, and `s_nu` in incorrect moment slots. Existing first-order audits detect that defect, but the older second-order gate only perturbed `s_e` and `s_eps`. This work closes the remaining second-order validation debt for `s_q`, `s_pi`, `tau`, and a mixed `tau+s_q` direction.

The physical motivation is SUBOFF geometry/wall-parameter optimization: Hessian-vector products are required by second-order optimization and sensitivity analysis. This report does not claim a SUBOFF drag error or engineering acceptance.

## 2. Method

- Deterministic FP64 D3Q19 state with shape `[4, 5, 6]` and `2` steps per case.
- Three scopes: periodic, soft geometry, and inlet/outlet/free-slip boundary closures.
- Four normalized directions: `s_q`, `s_pi`, `tau`, and `tau+s_q`.
- Three HVP comparisons: double backward on the GEMM chain, double backward on the eager chain, and central differences of first-order AD gradients.
- Scalar directional second derivative compared with Richardson-extrapolated central differences of the loss.
- The pre-fix relaxation-rate ordering is retained as a negative control.

## 3. Results

All 12/12 fixed-kernel cases meet the predeclared limits. The legacy ordering is detected in 12/12 cases.

| quantity | maximum observed | predeclared limit | observed/limit |
|---|---:|---:|---:|
| Forward vs eager | 1.313378e-17 | 1.0e-12 | 1.313e-05 |
| First gradient vs eager | 1.237819e-16 | 1.0e-09 | 1.238e-07 |
| HVP vs eager | 1.194238e-16 | 1.0e-09 | 1.194e-07 |
| HVP vs gradient central difference | 3.234313e-10 | 1.0e-06 | 3.234e-04 |
| Scalar v.Hv vs Richardson D2 | 7.751852e-06 | 1.0e-04 | 7.752e-02 |

## 4. Figure explanation

The progress report embeds a log-scale bar chart of maximum observed error divided by each predeclared limit. No velocity/pressure cloud map is produced because this is a derivative-contract test on synthetic solver-local states; a cloud map cannot establish HVP correctness and would imply a physical-flow validation that was not performed.

## 5. Notes and limitations

- FP64 only; small grids and two-step rollouts.
- No mixed-precision backward, checkpointed long rollout, distributed sharding, or accelerator execution.
- The eager and GEMM chains share streaming and boundary code; the collision operator is the independent comparison.
- Finite-difference errors are nonzero by construction; the table reports the observed values rather than replacing them with zero.
- The legacy control is deliberately incorrect and is not a production path.
- Independent engineering review remains pending. This work does not replace professional review or sign-off for safety-related marine applications.

## 6. Error judgement

The numerical derivative quantities are below their predeclared limits as shown above. The maximum HVP-to-finite-difference relative L2 error is 3.234313e-10, and the maximum scalar second-derivative relative error is 7.751852e-06.

A SUBOFF `C_T`-versus-experiment error and the question “is it <3%?” are **not evaluated**: this task has no physical SUBOFF run or experimental reference. No engineering-pass claim is made.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1552-41_mrt_full_rate_second_order.py --output docs/theme-adapp-1230-1552-41/results.json --markdown docs/theme-adapp-1230-1552-41/report.md
PYTHONPATH=src python3 tools/theme-adapp-1230-1552-41_mrt_full_rate_second_order.py --check docs/theme-adapp-1230-1552-41/results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-1552-41_mrt_full_rate_second_order.py
```

## Evidence identity

- Harness SHA-256: `cdfb78df28fa23eacdf5437ba3790dc9fa5c572189e5615ad0fccb076315fdb4`
- Input-state SHA-256: `2967d599b1c60a0a70f172be028df7414762fa051b0f60a3c979ab3b67e26165`
- Probe SHA-256: `460403b31c5e4ff45a72e772cf5c007c562db5ae4ffda40d7ba25a9061d2ec3e`
- Source hashes are recorded in `results.json`; the strict checker rejects source, input, threshold, raw-record, metric, summary, and verdict mutations.
