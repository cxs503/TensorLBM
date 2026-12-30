# Mixed-VJP second-order AD gate

Cases: 5; passed: 5; failed: 0.

| case | HVP available | HVP vs FD | HVP vs FP64 | verdict |
|---|---:|---:|---:|---|
| direct_short_k4 | True | 9.095780614334706e-08 | 9.096657189244756e-08 | PASS |
| direct_tall_k7 | True | 5.4524123694073304e-08 | 5.450050176037282e-08 | PASS |
| d3q19_split | True | 3.4963730557453384e-07 | 3.4963175161512315e-07 | PASS |
| d3q19_packed | True | 3.525459786360991e-07 | 3.5254568136689017e-07 | PASS |
| bf16_double_backward_guard | n/a | n/a | n/a | PASS (RuntimeError) |

Thresholds: HVP relative L2 versus an FP64 first-order-gradient central difference <=1e-6 and versus the FP64 HVP <=1e-6.
The FP32-gradient finite-difference column is diagnostic only: differencing rounded FP32 gradients has O(eps32/h) noise, while double backward differentiates the smooth cast surrogate.
The BF16 quantized VJP is first-order only; double backward must raise explicitly.
This gate validates synthetic AD consistency, not physical flow accuracy.
