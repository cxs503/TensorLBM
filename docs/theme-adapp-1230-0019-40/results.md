# T10 mixed-precision AD gradient error bound (bf16 backward, FP64 accumulation)

Scheme: FP64 GEMM forward; VJP quantized to the arm dtype (FP32 / BF16 with FP32
accumulation); gradient accumulated in FP64.  Grid: L=12 SUBOFF bare hull
(25x25x72), Re=1000, checkpoint=True, four shape parameters.

| steps | arm | loss | rel vs FP64 | gate | pass |
|---:|---|---:|---:|---:|:---:|
| 20 | fp64 (ref) | 12.3111064508 | 0 (reference) | - | - |
| 20 | fp32 | 12.3111064508 | 5.260e-08 | <=0.0001 | yes |
| 20 | bf16 | 12.3111064508 | 2.153e-03 | <=0.05 | yes |
| 20 | FD (ref check) | - | 4.816e-07 | <=1e-05 | yes |
| 40 | fp64 (ref) | 8.32149374583 | 0 (reference) | - | - |
| 40 | fp32 | 8.32149374583 | 1.166e-07 | <=0.0001 | yes |
| 40 | bf16 | 8.32149374583 | 4.237e-03 | <=0.05 | yes |
| 40 | FD (ref check) | - | 6.685e-07 | <=1e-05 | yes |

Long-term stability (predeclared: rel(40) <= 2*rel(20) + 1e-6):

* fp32: 1.166e-07 vs 2*5.260e-08+1e-6 -> pass
* bf16: 4.237e-03 vs 2*2.153e-03+1e-6 -> pass

Per-parameter gradients (FP64 reference / FP32 / BF16 / FD):

| steps | param | fp64 | fp32 | bf16 | fd |
|---:|---|---:|---:|---:|---:|
| 20 | r_over_l | -145.78478 | -145.784772 | -146.098206 | -145.78478 |
| 20 | l_over_d_mult | -5.38058233 | -5.38058281 | -5.36009613 | -5.38065258 |
| 20 | nose_len_mult | -0.175557096 | -0.175557117 | -0.174770384 | -0.175557103 |
| 20 | stern_len_mult | -0.449801121 | -0.449801176 | -0.447583181 | -0.44980113 |
| 40 | r_over_l | -103.681825 | -103.681813 | -104.120457 | -103.681825 |
| 40 | l_over_d_mult | -3.57526552 | -3.57526629 | -3.54610267 | -3.57533488 |
| 40 | nose_len_mult | -0.105317747 | -0.10531778 | -0.10401972 | -0.105317755 |
| 40 | stern_len_mult | -0.268200734 | -0.268200807 | -0.265772363 | -0.268200738 |

All gates passed: **true** (8/8).
