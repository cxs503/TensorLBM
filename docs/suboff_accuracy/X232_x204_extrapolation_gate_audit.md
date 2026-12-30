# X232 — residual audit of the X204 extrapolation gate

## 1. Case and contract

X204 correctly rejects the X184 pure-power extrapolation, but its companion `extrapolation_gate` is a pure function with a reduced signature. The reviewed contract is whether that function can safely classify a complete stair-step extrapolation payload as engineering eligible.

## 2. Method

Twelve predeclared single-concept payload mutations are projected into X204's signature. X232 independently validates sample cardinality/uniqueness, full-fit and gate consistency, the `L_for_2pct=(0.02*C_INF/A)^(-1/p)` identity, leave-one-out count/coverage/domain, and the frozen 2x spread limit. No solver steps or remote jobs are used.

## 3. Results

| metric | value |
|---|---:|
| X204 false accepts | 12/12 |
| X232 strict rejections | 12/12 |
| legal controls accepted | 6/6 |
| canonical old/strict eligible | True / True |

### Mutation campaign

| id | mutation | X204 eligible | X232 eligible | first X232 violations |
|---|---|---:|---:|---|
| M01 | single_observation | True | False | at_least_three_distinct_lengths_required, loo_record_count_does_not_match_lengths, loo_omitted_lengths_do_not_cover_sample |
| M02 | duplicate_lengths | True | False | duplicate_lengths, loo_omitted_lengths_do_not_cover_sample |
| M03 | loo_count_too_few | True | False | loo_record_count_does_not_match_lengths, loo_omitted_lengths_do_not_cover_sample |
| M04 | loo_count_too_many | True | False | loo_record_count_does_not_match_lengths, loo_omitted_lengths_do_not_cover_sample |
| M05 | loo_all_outside_domain | True | False | loo_records[0]: l_for_2pct_outside_observed_domain, loo_records[1]: l_for_2pct_outside_observed_domain, loo_records[2]: l_for_2pct_outside_observed_domain |
| M06 | loo_one_outside_domain_below_2x | True | False | loo_records[3]: l_for_2pct_outside_observed_domain |
| M07 | loo_omitted_identity_not_covering | True | False | loo_omitted_lengths_do_not_cover_sample |
| M08 | gate_l2_does_not_match_fit | True | False | gate.l_for_2pct does not match full fit |
| M09 | zero_amplitude_with_finite_l2 | True | False | full_fit: full_fit.A must be finite and positive |
| M10 | nonpositive_exponent_with_finite_l2 | True | False | full_fit: full_fit.p must be finite and positive |
| M11 | gate_asymptote_does_not_match_fit | True | False | gate.C_INF does not match full fit |
| M12 | loo_fit_identity_inconsistent | True | False | loo_records[2]: l_for_2pct identity mismatch |

### Legal controls

| id | control | X204 eligible | X232 eligible |
|---|---|---:|---:|
| L01 | key_reorder | True | True |
| L02 | lengths_reorder | True | True |
| L03 | loo_records_reorder | True | True |
| L04 | integer_equivalent_gate_l2 | True | True |
| L05 | float_roundoff_within_identity_tolerance | True | True |
| L06 | extra_resolution_with_complete_loo | True | True |

## 4. Figure

The progress report contains a mutation acceptance/rejection chart. No field cloud is produced because this static gate audit executes zero solver steps.

## 5. Findings and limitations

- **HIGH X232-F1** — X204 does not validate sample cardinality/uniqueness or leave-one-out count, coverage, and domain (M01-M07).
- **HIGH X232-F2** — X204 does not bind the gate projection or leave-one-out records to the fitted `C_INF/A/p/L_for_2pct` identity (M08-M12).
- **MEDIUM X232-F3** — Existing X204 tests do not cover these structural and identity failure modes.

The canonical payload is synthetic. This audit does not establish physical C_T accuracy, stationarity, grid convergence, or engineering acceptance. Different-model independent review is pending.

## 6. Error judgment and disposition

The result is a gate-contract defect count, not a physical error percentage. The question whether SUBOFF C_T is below 3% is **not evaluated**. Disposition: **request changes to X204 before `extrapolation_gate` is reused as an SP1 evidence authority**. The X232 companion gate is implementation complete, pending independent review.

## 7. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x232_x204_extrapolation_gate_audit.py --write
PYTHONPATH=. python3 tools/suboff_accuracy/x232_x204_extrapolation_gate_audit.py --check
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x232_test_x204_extrapolation_gate_audit.py
```
