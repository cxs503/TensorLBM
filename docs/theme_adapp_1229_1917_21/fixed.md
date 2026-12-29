# AD/FD verifier adversarial audit

Verifier source SHA256: `8075b46043f1abc43afd96c30425da1ad7dd84be8c8a959afb16996235d78618`

| mutation | outcome | problems | first problem / exception |
|---|---|---:|---|
| rename_direction | REJECTED | 1 | directions[0] name differs from the scenario manifest |
| reverse_directions | REJECTED | 50 | directions[0] name differs from the scenario manifest |
| drop_direction | REJECTED | 1 | directions: expected 12 entries, got 11 |
| duplicate_direction | REJECTED | 3 | directions[0] name differs from the scenario manifest |
| flip_informational | REJECTED | 1 | directions[0] informational differs from the scenario manifest |
| restore_informational | REJECTED | 1 | directions[11] informational differs from the scenario manifest |
| change_param | REJECTED | 1 | directions[0] param differs from the scenario manifest |
| change_kind | REJECTED | 1 | directions[0] kind differs from the scenario manifest |
| change_steps | REJECTED | 1 | directions[0] steps differs from the scenario manifest |
| change_shape | REJECTED | 1 | directions[0] shape differs from the scenario manifest |
| change_note | REJECTED | 1 | directions[0] note differs from the scenario manifest |
| change_config_seed | REJECTED | 1 | config seed differs from the predeclared value |
| change_config_threads_type | REJECTED | 1 | config threads: must be a positive integer |
| change_config_tau | REJECTED | 1 | config tau0 differs from the predeclared value |
| change_config_shape | REJECTED | 1 | config periodic_shape differs from the predeclared value |
| add_config_key | REJECTED | 1 | config: unknown keys ['unexpected'] |
| add_threshold_key | REJECTED | 1 | thresholds: unknown keys ['unexpected'] |
| relax_threshold | REJECTED | 1 | threshold fp64_rtol differs from the predeclared constant |
| add_direction_key | REJECTED | 1 | directions[0]: unknown keys ['unexpected'] |
| add_summary_key | REJECTED | 1 | summary: unknown keys ['unexpected'] |
| add_top_level_key | REJECTED | 1 | payload: unknown keys ['unexpected'] |
| missing_config_key | REJECTED | 1 | config: missing keys ['seed'] |
| missing_direction_key | REJECTED | 1 | directions[0]: missing keys ['ad64'] |
| wrong_numeric_type | REJECTED | 1 | directions[0] ad64: must be a finite number |
| bool_as_config_number | REJECTED | 1 | config threads: must be a positive integer |
| nonfinite_config | REJECTED | 1 | payload.config.tau0: non-finite number |
| nonfinite_numeric | REJECTED | 1 | payload.directions[0].ad64: non-finite number |
| null_direction | REJECTED | 1 | directions[0]: must be an object |
| wrong_directions_type | REJECTED | 1 | directions: must be a list |
| nonempty_verify_mismatches | REJECTED | 1 | verify_mismatches: prior verification failures are declared |
| add_nested_row_key | REJECTED | 1 | directions[0].fp64_rows[0]: unknown keys ['unexpected'] |
| missing_nested_row_key | REJECTED | 1 | directions[0].fp64_rows[0]: missing keys ['loss_plus'] |
| summary_numeric_string | REJECTED | 1 | summary fp64_best_max_rel: must be a finite number |
| summary_float_as_int | REJECTED | 1 | summary floor_points: must be an integer |
| config_float_as_int | REJECTED | 1 | config threads: must be a positive integer |
| direction_steps_float | REJECTED | 2 | directions[0] steps differs from the scenario manifest |
| direction_informational_int | REJECTED | 2 | directions[0] informational differs from the scenario manifest |

## Summary

- mutations: 37
- rejected: 37
- accepted PASS: 0
- accepted non-PASS: 0
- crashes: 0
- all rejected without crash: True
