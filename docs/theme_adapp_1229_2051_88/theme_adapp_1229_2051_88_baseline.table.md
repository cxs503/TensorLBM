# theme-adapp-1229-2051-88 — SUBOFF AD physical-config contract

## Predeclared invalid configurations

- total: 50
- accepted at construction: 47
- rejected with ValueError: 1
- rejected with another exception: 2

| case | accepted | error type | error |
|---|---:|---|---|
| L_zero | true | - |  |
| L_negative | true | - |  |
| L_nan | false | ValueError | cannot convert float NaN to integer |
| L_pos_inf | false | OverflowError | cannot convert float infinity to integer |
| L_neg_inf | false | OverflowError | cannot convert float infinity to integer |
| L_bool | true | - |  |
| L_string | true | - |  |
| L_tensor | true | - |  |
| re_zero | true | - |  |
| re_negative | true | - |  |
| re_nan | true | - |  |
| re_pos_inf | true | - |  |
| re_neg_inf | true | - |  |
| re_bool | true | - |  |
| re_string | true | - |  |
| u_in_zero | true | - |  |
| u_in_negative | true | - |  |
| u_in_nan | true | - |  |
| u_in_pos_inf | true | - |  |
| u_in_neg_inf | true | - |  |
| u_in_bool | true | - |  |
| u_in_string | true | - |  |
| u_in_complex | true | - |  |
| u_in_vector_tensor | true | - |  |
| rho0_zero | true | - |  |
| rho0_negative | true | - |  |
| rho0_nan | true | - |  |
| rho0_pos_inf | true | - |  |
| rho0_neg_inf | true | - |  |
| rho0_bool | true | - |  |
| epsilon_zero | true | - |  |
| epsilon_negative | true | - |  |
| epsilon_nan | true | - |  |
| epsilon_pos_inf | true | - |  |
| epsilon_neg_inf | true | - |  |
| epsilon_bool | true | - |  |
| n_steps_zero | true | - |  |
| n_steps_negative | true | - |  |
| n_steps_fractional | true | - |  |
| n_steps_bool | true | - |  |
| probe_start_negative | true | - |  |
| probe_start_fractional | true | - |  |
| probe_start_bool | true | - |  |
| probe_start_at_end | true | - |  |
| dtype_unknown | true | - |  |
| dtype_integer | true | - |  |
| wall_method_unknown | true | - |  |
| device_unknown | true | - |  |
| checkpoint_non_bool | true | - |  |
| mults_non_mapping | true | - |  |

## Valid FP64 numerical fingerprint

- grid: `24 x 8 x 8`
- steps: 2
- loss: `102.40858218379543`
- state/probe SHA-256: `ca20aa98c934341ecf924f12dd1cca94d3a643ebed1552d99dd291f81755116a`
- all finite: `true`

## Tensor inlet-speed gradient

- AD: `-1705.1485413085468`
- central difference: `-1705.1485886767634`
- relative error: `2.777952e-08`
- tolerance: `1.0e-06`
- passed: `true`
