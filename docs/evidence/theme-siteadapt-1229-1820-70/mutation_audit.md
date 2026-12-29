# T14 retest gate mutation audit

- Baseline passed: `True`
- Mutations detected: `20/20`
- All detected: `True`

| mutation | detected | finding codes |
|---|---|---|
| nonzero_rc | True | nonzero_rc |
| negative_waited | True | below_minimum |
| zero_wall | True | nonpositive_number, wall_below_wait |
| unknown_batch | True | invalid_batch |
| zero_memtotal | True | nonpositive_number |
| low_affinity | True | below_minimum |
| empty_counted_rounds | True | ledger_count_mismatch, missing_aggregate_values, no_counted_rounds |
| truncated_round | True | truncated_round |
| incomplete_done | True | incomplete_round |
| ok_above_items | True | invalid_ok_count |
| ledger_count_mismatch | True | ledger_count_mismatch |
| utilisation_tamper | True | aggregate_mismatch, utilisation_mismatch |
| effective_efficiency_tamper | True | aggregate_mismatch, efficiency_mismatch |
| waste_tamper | True | aggregate_mismatch, waste_closure, waste_mismatch, waste_pct_mismatch |
| closure_tamper | True | waste_closure |
| missing_batch | True | invalid_batch |
| missing_waited | True | missing_field |
| missing_rc | True | missing_field |
| batch_mem_mismatch | True | batch_mem_mismatch |
| aggregate_mean_tamper | True | aggregate_mismatch |
