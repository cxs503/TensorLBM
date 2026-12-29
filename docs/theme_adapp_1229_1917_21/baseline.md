# AD/FD verifier adversarial audit

Verifier source SHA256: `ff36c69dd1c3205681fc9d98ca9308bf434f2b5628215bf302aea47ca4c423ac`

| mutation | outcome | problems | first problem / exception |
|---|---|---:|---|
| rename_direction | ACCEPTED_PASS | 0 |  |
| reverse_directions | ACCEPTED_PASS | 0 |  |
| drop_direction | ACCEPTED_PASS | 0 |  |
| duplicate_direction | ACCEPTED_PASS | 0 |  |
| flip_informational | ACCEPTED_PASS | 0 |  |
| restore_informational | ACCEPTED_NONPASS | 0 |  |
| change_param | ACCEPTED_PASS | 0 |  |
| change_kind | ACCEPTED_PASS | 0 |  |
| change_steps | ACCEPTED_PASS | 0 |  |
| change_shape | ACCEPTED_PASS | 0 |  |
| change_note | ACCEPTED_PASS | 0 |  |
| change_config_seed | ACCEPTED_PASS | 0 |  |
| change_config_threads_type | ACCEPTED_PASS | 0 |  |
| change_config_tau | ACCEPTED_PASS | 0 |  |
| change_config_shape | ACCEPTED_PASS | 0 |  |
| add_config_key | ACCEPTED_PASS | 0 |  |
| add_threshold_key | ACCEPTED_PASS | 0 |  |
| relax_threshold | REJECTED | 1 | threshold fp64_rtol differs from the predeclared constant |
| add_direction_key | ACCEPTED_PASS | 0 |  |
| add_summary_key | ACCEPTED_PASS | 0 |  |
| add_top_level_key | ACCEPTED_PASS | 0 |  |
| missing_config_key | ACCEPTED_PASS | 0 |  |
| missing_direction_key | CRASH | 0 | KeyError: 'ad64' |
| wrong_numeric_type | CRASH | 0 | TypeError: unsupported operand type(s) for -: 'float' and 'str' |
| bool_as_config_number | ACCEPTED_PASS | 0 |  |
| nonfinite_config | ACCEPTED_PASS | 0 |  |
| nonfinite_numeric | REJECTED | 102 | periodic_tau: fp64_best_rel mismatch |
| null_direction | CRASH | 0 | TypeError: 'NoneType' object is not subscriptable |
| wrong_directions_type | CRASH | 0 | ValueError: max() arg is an empty sequence |
| nonempty_verify_mismatches | ACCEPTED_PASS | 0 |  |
| add_nested_row_key | ACCEPTED_PASS | 0 |  |
| missing_nested_row_key | CRASH | 0 | KeyError: 'loss_plus' |
| summary_numeric_string | ACCEPTED_PASS | 0 |  |
| summary_float_as_int | ACCEPTED_PASS | 0 |  |
| config_float_as_int | ACCEPTED_PASS | 0 |  |
| direction_steps_float | ACCEPTED_PASS | 0 |  |
| direction_informational_int | ACCEPTED_PASS | 0 |  |

## Summary

- mutations: 37
- rejected: 2
- accepted PASS: 29
- accepted non-PASS: 1
- crashes: 5
- all rejected without crash: False
