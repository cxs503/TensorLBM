# theme_adapp_1229_2056_93 — differentiable Guo body force on the GEMM LBM step

Schema: `theme_adapp_1229_2056_93_forced_step/v1`; overall: **PASS**

## Exact discrete invariants

| quantity | value | limit | pass |
|---|---|---|---|
| per-cell momentum balance, uniform force | 2.255e-16 | 1e-12 | True |
| per-cell momentum balance, spatial force | 3.192e-16 | 1e-12 | True |
| 5-step uniform-force ramp max abs err | 4.918e-17 | 1e-12 | True |
| 5-step density drift | 9.992e-16 | 1e-12 | True |
| zero force bitwise identical (split / packed) | True / True | True | True |
| split vs packed relative diff | 4.367e-17 | 1e-13 | True |

## AD correctness

| direction | relative error | limit | pass |
|---|---|---|---|
| uniform force vs analytic | 3.656e-16 | 1e-12 | True |
| non-uniform force vs central FD | 3.948e-11 | 1e-06 | True |
| input state vs central FD | 9.907e-11 | 1e-06 | True |
| tau vs central FD | 7.922e-11 | 1e-06 | True |
| soft-band force vs central FD | 4.838e-12 | 1e-06 | True |
| soft-band weight vs central FD | 4.861e-08 | 1e-06 | True |
| plane-boundary force vs central FD | 9.741e-11 | 1e-06 | True |

## Application and fail-closed contract

- Newton calibration: recovered force 2.500000000000e-03 vs analytic 2.500000000000e-03 (relative 5.898e-15, limit 1e-10)
- invalid force inputs rejected: 18/18 (accepted: [])
- force rejected with non-BGK collisions: 2/2
- Guo term mass source max abs: 0.000e+00
