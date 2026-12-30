# Full-rate MRT GEMM second-order AD gate

## Scope and method

- Schema: `tensorlbm.ad.mrt_full_rate_second_order/v1`
- Cases: 12; passed: 12; failed: 0
- Legacy negative control detected: 12/12
- Precision: FP64; deterministic small D3Q19 states; two steps per case.
- Directions: `s_q`, `s_pi`, `tau` (therefore `s_nu`), and normalized `tau+s_q`.
- HVP sources: double backward, eager-chain double backward, and central differences of first-order AD gradients.
- The scalar directional second derivative is also compared with a Richardson-extrapolated central difference of the loss.

## Results

| scope | direction | forward | grad vs eager | HVP vs eager | HVP vs FD | scalar D2 | legacy detected |
|---|---|---:|---:|---:|---:|---:|:---:|
| periodic | s_q | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.883e-11 | 5.363e-06 | yes |
| periodic | s_pi | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.883e-11 | 6.841e-06 | yes |
| periodic | tau | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.234e-10 | 1.066e-06 | yes |
| periodic | tau+s_q | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.479e-10 | 1.133e-06 | yes |
| soft-geometry | s_q | 1.313e-17 | 1.238e-16 | 9.071e-17 | 3.163e-11 | 7.752e-06 | yes |
| soft-geometry | s_pi | 1.313e-17 | 1.238e-16 | 8.738e-17 | 4.072e-11 | 5.445e-06 | yes |
| soft-geometry | tau | 1.313e-17 | 1.238e-16 | 1.096e-16 | 3.191e-10 | 1.228e-07 | yes |
| soft-geometry | tau+s_q | 1.313e-17 | 1.238e-16 | 1.194e-16 | 1.459e-10 | 1.137e-07 | yes |
| boundaries | s_q | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.713e-11 | 2.247e-06 | yes |
| boundaries | s_pi | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.502e-11 | 3.477e-06 | yes |
| boundaries | tau | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.880e-10 | 3.585e-07 | yes |
| boundaries | tau+s_q | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.324e-10 | 9.066e-07 | yes |

## Interpretation and limits

The gate establishes numerical second-order consistency only for the declared synthetic cases. It does not validate a physical flow, grid convergence, long-time stability, or SUBOFF engineering accuracy. The legacy ordering is a deliberate negative control and is not a production path. Independent engineering review remains pending.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1552-41_mrt_full_rate_second_order.py --output docs/theme-adapp-1230-1552-41/results.json --markdown docs/theme-adapp-1230-1552-41/report.md
PYTHONPATH=src python3 tools/theme-adapp-1230-1552-41_mrt_full_rate_second_order.py --check docs/theme-adapp-1230-1552-41/results.json
```
