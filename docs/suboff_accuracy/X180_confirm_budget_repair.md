# X180 — strict repair of the X119 confirmation-budget gate

## Scope

This additive repair re-evaluates the five archived X119 rows without running a solver. It binds protocol plans to run metadata, checks budget identities and source hashes, enforces the Mach range, and prevents cheapest-path selection across different resolutions or protocols.

## Current archived rows

| Evidence | L | Re | Wall h | Node h | Strict status | First failure |
|---|---:|---:|---:|---:|---|---|
| l240_single_node_six_repeats | 240.0 | 1000 | 41.014600 | 41.014600 | WITHHELD | rc must be integer zero |
| l240_two_node_carried_over | 240.0 | n/a | 25.655267 | 51.310533 | WITHHELD | rc must be integer zero |
| l240_fast_reference_failed_probe | 240.0 | n/a | 16.323133 | 16.323133 | WITHHELD | budget_grade must be A or B |
| l120_ad_timed_loop | 120.0 | 1000 | 14.573067 | n/a | WITHHELD | budget_grade must be A or B |
| l90_mixed_precision_pilot | 90.0 | 1000000 | n/a | n/a | NOT_SUPPORTED | budget_absent |

Eligible rows: **0/5**. Selected candidate: **None**.

## Existing counterexample replay

| Source family | Cases | Correct classifications | Legacy X119 false accepts |
|---|---:|---:|---:|
| X125 | 9 | 9 | 9 |
| X135 | 23 | 23 | n/a |
| X141 | 18 | 18 | n/a |
| X143 | 13 | 13 | n/a |
| **Total** | **63** | **63** | **9** |

## Legal controls and new mutations

- X143 fully bound legal controls accepted: **8/8**.
- New single-concept mutations rejected: **12/12**.

| New mutation | Result | Reason |
|---|---|---|
| N01 — duplicate row id in candidate catalog | REJECTED | duplicate_row_id |
| N02 — cross-resolution candidates ranked as one cheapest path | REJECTED | multiple_comparability_groups |
| N03 — source path escapes repository | WITHHELD | source file path must stay inside the repository |
| N04 — duplicate source path | WITHHELD | source_files contains a duplicate path |
| N05 — node count changed without node-hour identity | WITHHELD | budget.node_hours is inconsistent with wall_h and nodes |
| N06 — non-finite step time | WITHHELD | budget.s_per_step must be positive and finite |
| N07 — boolean step count | WITHHELD | budget.steps must be a positive integer |
| N08 — sample fraction above one | WITHHELD | protocol_plan sample fraction is outside the frozen 20-percent to 100-percent range |
| N09 — row warm metadata contradicts plan | WITHHELD | row warm metadata is not bound to protocol_plan |
| N10 — Mach at excluded 0.25 limit | WITHHELD | Mach must be finite and in [0, 0.25) |
| N11 — uppercase source hash | WITHHELD | source file sha256 must be 64 lowercase hexadecimal characters |
| N12 — absolute source path | WITHHELD | source file path must stay inside the repository |

## Invariants

- `all_63_existing_cases_correct`: **True**
- `all_8_legal_controls_accepted`: **True**
- `all_12_new_mutations_rejected`: **True**
- `current_archive_has_zero_eligible`: **True**
- `current_archive_has_no_selected_candidate`: **True**

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x180_confirm_budget_repair.py
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x180_confirm_budget_repair.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x180_test_confirm_budget_repair.py
```

## Limitations

- No solver steps, remote jobs, accelerator jobs, physical C_T values, or stationarity statistics were produced.
- The five archived rows remain cost-only evidence; none is promoted to a confirmation candidate.
- Independent model review and engineering acceptance remain not run/pending.
