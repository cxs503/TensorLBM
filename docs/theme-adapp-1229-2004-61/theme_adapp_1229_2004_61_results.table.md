# Forward/reverse AD duality results

Cases: 10; passed: 10; failed: 0.

| case | JVP–VJP rel | JVP–FD rel | JVP norm | VJP norm | result |
|---|---:|---:|---:|---:|---|
| periodic_bgk_split | 1.282e-16 | 8.919e-09 | 3.698e+00 | 3.075e-02 | PASS |
| periodic_bgk_packed | 4.274e-16 | 6.564e-09 | 4.473e+00 | 4.301e-02 | PASS |
| periodic_mrt_rate | 2.620e-16 | 1.760e-09 | 4.553e+00 | 3.623e-02 | PASS |
| periodic_cumulant_rate | 3.383e-16 | 1.553e-09 | 4.868e+00 | 3.550e-02 | PASS |
| soft_band_multioutput | 8.543e-16 | 2.058e-09 | 4.847e+00 | 6.073e-02 | PASS |
| soft_full_weight | 1.516e-15 | 3.033e-09 | 4.654e+00 | 4.378e-02 | PASS |
| suboff_closures_inlet | 1.611e-16 | 2.315e-09 | 4.744e+00 | 3.461e-02 | PASS |
| convective_outlet_history | 2.993e-16 | 7.416e-09 | 4.855e+00 | 5.202e-02 | PASS |
| rollout_plain | 3.494e-16 | 2.966e-09 | 1.234e+00 | 9.549e-03 | PASS |
| rollout_checkpoint | 3.494e-16 | 2.966e-09 | 1.234e+00 | 9.549e-03 | PASS |

Limits: JVP–VJP relative error ≤ 1e-10; JVP–FD relative error ≤ 1e-6; both AD norms must exceed 1e-12.

This is a software derivative-identity check, not a physical-flow validation. Independent review is pending.
