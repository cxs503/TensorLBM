# theme-adapp-1229-2030-75: collision-rate contract

Phase: `before`

## Invalid-rate behaviour

| case | accepted | exception | finite |
|---|---:|---|---:|
| mrt_bool_tensor | true | - | true |
| mrt_complex_tensor | true | - | true |
| mrt_zero | true | - | true |
| mrt_negative | true | - | true |
| mrt_two | true | - | true |
| mrt_above_two | true | - | true |
| cumulant_bool_tensor | false | RuntimeError | - |
| cumulant_complex_tensor | true | - | true |
| cumulant_zero | true | - | true |
| cumulant_negative | true | - | true |
| cumulant_two | true | - | true |
| cumulant_above_two | true | - | true |

## Legal FP64 rates

| case | AD | central FD | relative error | forward bitwise | pass |
|---|---:|---:|---:|---|---|
| mrt_s_e_0.2 | -0.12915423465601616 | -0.12915423461823394 | 2.925e-10 | true | true |
| mrt_s_e_1 | -0.12915423465601616 | -0.1291542346404384 | 1.206e-10 | true | true |
| mrt_s_e_1.8 | -0.12915423465601616 | -0.12915423472925625 | 5.671e-10 | true | true |
| mrt_s_eps_0.2 | 0.028003623707954322 | 0.028003623708805488 | 3.039e-11 | true | true |
| mrt_s_eps_1 | 0.028003623707954322 | 0.028003623742112179 | 1.220e-09 | true | true |
| mrt_s_eps_1.8 | 0.028003623707954322 | 0.028003623753214409 | 1.616e-09 | true | true |
| mrt_s_q_0.2 | 0.031216113727573026 | 0.031216113760557104 | 1.057e-09 | true | true |
| mrt_s_q_1 | 0.031216113727573026 | 0.031216113727250413 | 1.033e-11 | true | true |
| mrt_s_q_1.8 | 0.031216113727573026 | 0.031216113705045952 | 7.216e-10 | true | true |
| mrt_s_pi_0.2 | -0.056001667096415172 | -0.056001667048111152 | 8.625e-10 | true | true |
| mrt_s_pi_1 | -0.056001667096415172 | -0.056001667136928994 | 7.234e-10 | true | true |
| mrt_s_pi_1.8 | -0.056001667096415172 | -0.056001667148031224 | 9.217e-10 | true | true |
| cumulant_omega_b_0.2 | -0.051848524084817826 | -0.051848524096342878 | 2.223e-10 | true | true |
| cumulant_omega_b_1 | -0.051848524084817826 | -0.051848524074138418 | 2.060e-10 | true | true |
| cumulant_omega_b_1.8 | -0.051848524084817826 | -0.051848524096342878 | 2.223e-10 | true | true |
| cumulant_omega_even_0.2 | -0.083257261372681968 | -0.083257261318525622 | 6.505e-10 | true | true |
| cumulant_omega_even_1 | -0.083257261372681968 | -0.083257261362934543 | 1.171e-10 | true | true |
| cumulant_omega_even_1.8 | -0.083257261372681968 | -0.083257261374036773 | 1.627e-11 | true | true |

## Summary

- invalid cases: 12
- invalid accepted: 11
- invalid ValueError rejections: 0
- valid cases: 18
- valid pass: 18
- maximum AD/FD relative error: 1.616e-09
