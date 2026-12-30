# Mixed-VJP second-order AD gate

Cases: 5; passed: 0; failed: 5.

| case | HVP available | HVP vs FD | HVP vs FP64 | verdict |
|---|---:|---:|---:|---|
| direct_short_k4 | False | None | None | FAIL |
| direct_tall_k7 | False | None | None | FAIL |
| d3q19_split | True | 1.0034014732068475 | 1.0034014732063632 | FAIL |
| d3q19_packed | False | None | None | FAIL |
| bf16_double_backward_guard | n/a | n/a | n/a | FAIL (None) |

Thresholds: HVP relative L2 versus an FP64 first-order-gradient central difference <=1e-6 and versus the FP64 HVP <=1e-6.
The FP32-gradient finite-difference column is diagnostic only: differencing rounded FP32 gradients has O(eps32/h) noise, while double backward differentiates the smooth cast surrogate.
The BF16 quantized VJP is first-order only; double backward must raise explicitly.
This gate validates synthetic AD consistency, not physical flow accuracy.
