# theme-adapp-1229-1902-12: collision-rate domain audit

## Scope

The audit probes every MRT and D3Q19 cumulant rate accepted by `differentiable_step_gemm` on a deterministic non-equilibrium FP64 state.

## Invalid-rate contract

| collision | key | accepted | fail-closed | finite output | max abs output |
|---|---|---:|---:|---:|---:|
| mrt | s_e | True | False | True | 6.345210779397397 |
| mrt | s_e | True | False | True | 6.568139927506014 |
| mrt | s_e | True | False | True | 12.528447913459063 |
| mrt | s_e | True | False | True | 12.8488685689959 |
| mrt | s_e | False | True | False | None |
| mrt | s_e | False | True | False | None |
| mrt | s_eps | True | False | True | 5.019127061800964 |
| mrt | s_eps | True | False | True | 5.264445407694873 |
| mrt | s_eps | True | False | True | 12.421653201511658 |
| mrt | s_eps | True | False | True | 12.83642196782849 |
| mrt | s_eps | False | True | False | None |
| mrt | s_eps | False | True | False | None |
| mrt | s_q | True | False | True | 9.933040603610655 |
| mrt | s_q | True | False | True | 9.933040603610655 |
| mrt | s_q | True | False | True | 9.933040603610655 |
| mrt | s_q | True | False | True | 9.933040603610655 |
| mrt | s_q | False | True | False | None |
| mrt | s_q | False | True | False | None |
| mrt | s_pi | True | False | True | 9.933040603610655 |
| mrt | s_pi | True | False | True | 9.933040603610655 |
| mrt | s_pi | True | False | True | 9.933040603610655 |
| mrt | s_pi | True | False | True | 9.933040603610655 |
| mrt | s_pi | False | True | False | None |
| mrt | s_pi | False | True | False | None |
| cumulant | omega_b | True | False | True | 2.9354236565571616 |
| cumulant | omega_b | True | False | True | 2.9354236565571616 |
| cumulant | omega_b | True | False | True | 14.394000059096975 |
| cumulant | omega_b | True | False | True | 15.06688343572434 |
| cumulant | omega_b | False | True | False | None |
| cumulant | omega_b | False | True | False | None |
| cumulant | omega_odd | True | False | True | 7.665166292823332 |
| cumulant | omega_odd | True | False | True | 7.665166292823332 |
| cumulant | omega_odd | True | False | True | 7.665166292823332 |
| cumulant | omega_odd | True | False | True | 7.665166292823332 |
| cumulant | omega_odd | False | True | False | None |
| cumulant | omega_odd | False | True | False | None |
| cumulant | omega_even | True | False | True | 7.925172027221164 |
| cumulant | omega_even | True | False | True | 7.836746795214978 |
| cumulant | omega_even | True | False | True | 8.30375857561291 |
| cumulant | omega_even | True | False | True | 8.38496114539602 |
| cumulant | omega_even | False | True | False | None |
| cumulant | omega_even | False | True | False | None |

## Valid-rate AD/FD contract

| collision | key | rate | AD | central difference | relative error | pass |
|---|---|---:|---:|---:|---:|---:|
| mrt | s_e | 0.20000000000000001 | 179.44717885597547 | 179.44717887985462 | 1.331e-10 | True |
| mrt | s_e | 1 | 1440.9927916962592 | 1440.9927916858578 | 7.218e-12 | True |
| mrt | s_e | 1.8 | 2702.5384045365431 | 2702.5384042644873 | 1.007e-10 | True |
| mrt | s_eps | 0.20000000000000001 | 151.65442955433815 | 151.6544293735933 | 1.192e-09 | True |
| mrt | s_eps | 1 | 1051.5477248191687 | 1051.5477247281524 | 8.655e-11 | True |
| mrt | s_eps | 1.8 | 1951.4410200839966 | 1951.4410198553378 | 1.172e-10 | True |
| mrt | s_q | 0.20000000000000001 | -113.58159427026311 | -113.581594405332 | 1.189e-09 | True |
| mrt | s_q | 1 | 13.386614456240277 | 13.386614227783866 | 1.707e-08 | True |
| mrt | s_q | 1.8 | 140.3548231827437 | 140.35482331564708 | 9.469e-10 | True |
| mrt | s_pi | 0.20000000000000001 | -76.03199125887528 | -76.031991056879633 | 2.657e-09 | True |
| mrt | s_pi | 1 | 0.7006737250116587 | 0.7006735813774867 | 2.050e-07 | True |
| mrt | s_pi | 1.8 | 77.43333870889856 | 77.433338447008282 | 3.382e-09 | True |
| cumulant | omega_b | 0.20000000000000001 | 386.95800570595213 | 386.95800560617499 | 2.579e-10 | True |
| cumulant | omega_b | 1 | 2514.9444186322448 | 2514.9444186354231 | 1.264e-12 | True |
| cumulant | omega_b | 1.8 | 4642.9308315585386 | 4642.9308313236106 | 5.060e-11 | True |
| cumulant | omega_odd | 0.20000000000000001 | 0 | 0 | 0.000e+00 | True |
| cumulant | omega_odd | 1 | 0 | 0 | 0.000e+00 | True |
| cumulant | omega_odd | 1.8 | 0 | 0 | 0.000e+00 | True |
| cumulant | omega_even | 0.20000000000000001 | -355.62592013759297 | -355.62592029236839 | 4.352e-10 | True |
| cumulant | omega_even | 1 | -10.543569199402393 | -10.543569487708737 | 2.734e-08 | True |
| cumulant | omega_even | 1.8 | 334.5387817387882 | 334.53878177169827 | 9.837e-11 | True |

## Summary

- invalid fail-closed: 14/42
- invalid silently accepted: 28
- valid AD/FD pass: 21/21
- maximum AD/FD relative error: 2.050e-07
- contract pass: False
