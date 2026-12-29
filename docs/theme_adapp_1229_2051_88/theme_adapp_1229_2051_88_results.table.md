# theme-adapp-1229-2051-88 — SUBOFF AD physical-config contract

## Predeclared invalid configurations

- total: 50
- accepted at construction: 0
- rejected with ValueError: 50
- rejected with another exception: 0

| case | accepted | error type | error |
|---|---:|---|---|
| L_zero | false | ValueError | L must be finite and positive |
| L_negative | false | ValueError | L must be finite and positive |
| L_nan | false | ValueError | L must be finite and positive |
| L_pos_inf | false | ValueError | L must be finite and positive |
| L_neg_inf | false | ValueError | L must be finite and positive |
| L_bool | false | ValueError | L must be a real scalar or 0-dim tensor |
| L_string | false | ValueError | L must be a real scalar or 0-dim tensor |
| L_tensor | false | ValueError | L must be a real scalar, not a tensor |
| re_zero | false | ValueError | re must be finite and positive |
| re_negative | false | ValueError | re must be finite and positive |
| re_nan | false | ValueError | re must be finite and positive |
| re_pos_inf | false | ValueError | re must be finite and positive |
| re_neg_inf | false | ValueError | re must be finite and positive |
| re_bool | false | ValueError | re must be a real scalar or 0-dim tensor |
| re_string | false | ValueError | re must be a real scalar or 0-dim tensor |
| u_in_zero | false | ValueError | u_in must be finite and positive |
| u_in_negative | false | ValueError | u_in must be finite and positive |
| u_in_nan | false | ValueError | u_in must be finite and positive |
| u_in_pos_inf | false | ValueError | u_in must be finite and positive |
| u_in_neg_inf | false | ValueError | u_in must be finite and positive |
| u_in_bool | false | ValueError | u_in must be a real scalar or 0-dim tensor |
| u_in_string | false | ValueError | u_in must be a real scalar or 0-dim tensor |
| u_in_complex | false | ValueError | u_in must be a real scalar or 0-dim tensor |
| u_in_vector_tensor | false | ValueError | u_in must be a real scalar or 0-dim tensor |
| rho0_zero | false | ValueError | rho0 must be finite and positive |
| rho0_negative | false | ValueError | rho0 must be finite and positive |
| rho0_nan | false | ValueError | rho0 must be finite and positive |
| rho0_pos_inf | false | ValueError | rho0 must be finite and positive |
| rho0_neg_inf | false | ValueError | rho0 must be finite and positive |
| rho0_bool | false | ValueError | rho0 must be a real scalar or 0-dim tensor |
| epsilon_zero | false | ValueError | epsilon must be finite and positive |
| epsilon_negative | false | ValueError | epsilon must be finite and positive |
| epsilon_nan | false | ValueError | epsilon must be finite and positive |
| epsilon_pos_inf | false | ValueError | epsilon must be finite and positive |
| epsilon_neg_inf | false | ValueError | epsilon must be finite and positive |
| epsilon_bool | false | ValueError | epsilon must be a real scalar or 0-dim tensor |
| n_steps_zero | false | ValueError | n_steps must be an integer >= 1 |
| n_steps_negative | false | ValueError | n_steps must be an integer >= 1 |
| n_steps_fractional | false | ValueError | n_steps must be an integer >= 1 |
| n_steps_bool | false | ValueError | n_steps must be an integer >= 1 |
| probe_start_negative | false | ValueError | probe_start must be an integer >= 0 |
| probe_start_fractional | false | ValueError | probe_start must be an integer >= 0 |
| probe_start_bool | false | ValueError | probe_start must be an integer >= 0 |
| probe_start_at_end | false | ValueError | probe_start must be smaller than n_steps |
| dtype_unknown | false | ValueError | dtype must name a floating-point torch dtype |
| dtype_integer | false | ValueError | dtype must name a floating-point torch dtype |
| wall_method_unknown | false | ValueError | wall_method must be 'periodic', 'free-slip' or 'freestream', got 'not_a_wall' |
| device_unknown | false | ValueError | invalid device 'not-a-device' |
| checkpoint_non_bool | false | ValueError | checkpoint must be a bool |
| mults_non_mapping | false | ValueError | mults must be a dict |

- overall contract passed: `true`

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
