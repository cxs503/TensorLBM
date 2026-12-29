# Results — theme_adapp_1229_1635_90

Generated from `results.json` by `examples/theme_adapp_1229_1635_90_mrt_cumulant_ad.py`; no number is transcribed by hand.

Config: D3Q19, grid [4, 4, 4], 3 steps, float64, seed 20261229, tau 0.8, loss = sum(probe * f_final), seeded fixed probe weights.

## Forward / gradient parity vs eager chain

| case | forward max abs | forward max rel | grad_f max rel | grad_tau GEMM | grad_tau eager | grad_tau rel |
|---|---|---|---|---|---|---|
| mrt_periodic | 0.000e+00 | 0.000e+00 | 0.000e+00 | -8.314283e-02 | -8.314283e-02 | 0.000e+00 |
| cumulant_periodic | 0.000e+00 | 0.000e+00 | 0.000e+00 | -4.990018e-02 | -4.990018e-02 | 0.000e+00 |
| mrt_mask | 0.000e+00 | 0.000e+00 | 0.000e+00 | -5.717740e-02 | -5.717740e-02 | 0.000e+00 |
| cumulant_mask | 0.000e+00 | 0.000e+00 | 0.000e+00 | -1.941198e-02 | -1.941198e-02 | 0.000e+00 |

## Rate gradient parity vs eager chain

| rate | GEMM | eager | rel |
|---|---|---|---|
| mrt.s_e | -5.806289e-03 | -5.806289e-03 | 0.000e+00 |
| cumulant.omega_b | -1.292749e-02 | -1.292749e-02 | 0.000e+00 |
| cumulant.omega_even | 6.793959e-02 | 6.793959e-02 | 0.000e+00 |

## AD vs centred finite differences (scalar step parameters)

| collision | param | value | AD | rel @ h=1e-4 | rel @ h=1e-5 |
|---|---|---|---|---|---|
| mrt | tau | 0.8 | -8.314283e-02 | 1.501e-08 | 6.379e-10 |
| mrt | s_e | 1.19 | -5.806289e-03 | 9.670e-11 | 8.319e-09 |
| cumulant | tau | 0.8 | -4.990018e-02 | 4.500e-09 | 3.722e-10 |
| cumulant | omega_b | 1.3 | -1.292749e-02 | 2.701e-10 | 1.945e-09 |
| cumulant | omega_even | 1.1 | 6.793959e-02 | 1.668e-12 | 5.553e-11 |

## Default path and omega_odd

- BGK default vs explicit `collision="bgk"`: max abs diff 0.000e+00
- BGK default vs legacy `stream_(collide_gemm(...))`: max abs diff 0.000e+00
- cumulant `omega_odd` 1.0 vs 1.4: max abs diff 0.000e+00; output requires_grad = False

## Verdict

thresholds: forward rel <= 1e-12, gradient rel vs eager <= 1e-09, AD vs FD rel <= 1e-06

checks passed: 29/29 — pass = True

