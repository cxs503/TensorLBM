# T14 canonical ledger contract audit

- Baseline ref: `3a65524da560a3420ad698600734c0efe9c99970`
- Baseline accepted invalid records: 9/12
- Current rejected invalid records: 12/12
- Current crashes: 0
- Expected reason codes present: True
- Legal controls accepted: 8/8
- Archived samples recomputed: 4/4
- Maximum sample relative error: 0.000e+00
- Fixed contract: True

| invalid case | path | baseline | current | expected code |
|---|---|---|---|---|
| useful_window_overclaim | compute | accepted | rejected | USEFUL_CORE_OVER_WINDOW |
| zero_useful_window_nonzero_core_time | compute | accepted | rejected | USEFUL_CORE_OVER_WINDOW |
| claimed_steps_without_calibration | compute | accepted | rejected | CALIBRATION_REQUIRED |
| claimed_steps_mismatch | compute | rejected | rejected | CALIBRATION_AS_NUMERATOR |
| peak_addition_regression | compute | rejected | rejected | PEAK_ADDITION |
| useful_over_wall_regression | compute | rejected | rejected | USEFUL_OVER_WALL |
| tampered_useful_steps_equiv | validate | accepted | rejected | STEPS_EQUIV_MISMATCH |
| string_useful_steps_equiv | validate | accepted | rejected | STEPS_EQUIV_MISMATCH |
| missing_useful_steps_equiv | validate | accepted | rejected | INVALID |
| nonnull_steps_without_calibration | validate | accepted | rejected | STEPS_EQUIV_MISMATCH |
| tampered_claimed_steps_in_record | validate | accepted | rejected | CALIBRATION_AS_NUMERATOR |
| self_consistent_but_impossible_window_record | validate | accepted | rejected | USEFUL_CORE_OVER_WINDOW |

Disposition: pending independent review; no engineering acceptance is self-declared.
