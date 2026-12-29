# T14 retest gate semantic adversarial audit

- Baseline ref: `e16423ac0`
- Current commit: `e872cd4a01604165ec0f7bf9264cb31935832240`
- Baseline history: 4/4
- Current history: 4/4
- Baseline accepted or crashed: 13/16
- Current rejected: 16/16
- Current crashes: 0
- Fixed contract: True

| mutation | baseline | current | current error codes |
|---|---|---|---|
| missing_rounds | accepted | rejected | counted_round_not_in_rounds, invalid_rounds |
| rounds_not_list | accepted | rejected | counted_round_not_in_rounds, invalid_rounds |
| missing_reproducibility | accepted | rejected | invalid_reproducibility |
| reproducibility_not_object | accepted | rejected | invalid_reproducibility |
| reproducibility_missing_metric | rejected | rejected | missing_field |
| fractional_counts | accepted | rejected | counted_round_mismatch, invalid_integer |
| fractional_n_ok | accepted | rejected | counted_round_mismatch, invalid_integer |
| fractional_round_count | accepted | rejected | invalid_integer |
| fractional_cores | accepted | rejected | invalid_integer |
| fractional_slots | accepted | rejected | invalid_integer |
| fractional_threads | accepted | rejected | invalid_integer |
| unhashable_round_id | crash | rejected | counted_round_not_in_rounds, invalid_round_id |
| counted_round_mismatch | accepted | rejected | counted_round_mismatch |
| negative_idle | rejected | rejected | below_minimum, counted_round_mismatch, waste_closure |
| aggregate_fractional_n | accepted | rejected | aggregate_count_mismatch |
| duplicate_round_id | rejected | rejected | counted_round_not_in_rounds, duplicate_round_id |

The baseline is loaded from the exact Git ref; the current validator is loaded from the working tree. A crash is counted as not rejected, never as a pass.

Disposition: pending independent review.
