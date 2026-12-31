# X119 — protocol-compliant SUBOFF confirmation budget

**Status:** `NO_VALIDATED_CHEAPEST_PATH`. No evidence row is promoted to a validated cheapest path.

## Frozen protocol budget

| Quantity | Value |
|---|---:|
| Warm-up flow-throughs | 2 |
| Sampled flow-through blocks | 8 |
| Minimum total flow-throughs | 10 |
| L=240 steps per flow-through | 24000 |
| L=240 minimum total steps | 240000 |
| Sample fraction | 80.0% |

A five-flow-through plan is rejected: after two warm-up flow-throughs it leaves only three sampled blocks, below the frozen eight-block requirement.

## Main anchor binding

- Re = 1.1647265091e+07
- C_T on the case WSA basis = 0.00314206627053
- Speed = 5.92 kn (3.045508480 m/s)
- Resistance = 87.4000 N

## Cost-only evidence

| Evidence | L | Re | s/step | Target steps | Wall h | Node h | Throughput grade | Budget grade | Selection |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| l240_single_node_six_repeats | 240 | 1000 | 0.615219 | 240000 | 41.0146 | 41.0146 | A | B | WITHHELD |
| l240_two_node_carried_over | 240 | n/a | 0.384829 | 240000 | 25.6553 | 51.3105 | B | B | WITHHELD |
| l240_fast_reference_failed_probe | 240 | n/a | 0.244847 | 240000 | 16.3231 | 16.3231 | C | C | WITHHELD |
| l120_ad_timed_loop | 120 | 1000 | 0.437192 | 120000 | 14.5731 | n/a | B | C | WITHHELD |
| l90_mixed_precision_pilot | 90 | 1000000 | 4.438118 | n/a | n/a | n/a | C | n/a | NOT_SUPPORTED |

Rows are not ranked across different L or step semantics. `cost_only_rows` in the JSON is arithmetic only and is explicitly not a recommendation.

## L=240 sensitivity

| Evidence | Low wall h | Mean/reference wall h | High wall h | Basis |
|---|---:|---:|---:|---|
| l240_single_node_six_repeats | 38.9685 | 41.0146 | 43.2043 | Throughput is measured; the 240000-step wall time is an extrapolation. |
| l240_two_node_carried_over | 25.6553 | 25.6553 | 25.6553 | Carried-over 2000-step point; long-run wall time remains extrapolated. |
| l240_fast_reference_failed_probe | 16.3231 | 16.3231 | 16.3231 | Reference only; the source probe failed and completed zero runs. |

## Coverage gate

| Dimension | REAL | WITHHELD | NOT_SUPPORTED |
|---|---:|---:|---:|
| L | 4 | 1 | 0 |
| Ma | 0 | 5 | 0 |
| lattice | 0 | 5 | 0 |
| GEMM | 0 | 5 | 0 |
| checkpoint | 0 | 5 | 0 |
| Re | 3 | 2 | 0 |
| collision | 0 | 5 | 0 |
| wall_treatment | 0 | 5 | 0 |

All rows are missing at least one required dimension. The six-repeat L=240 row also records a measured solver source hash that differs from the current source hash, so its GEMM routing cannot be transferred silently to the current executor.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x119_confirm_budget.py
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x119_confirm_budget.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x119_test_confirm_budget.py
```

## Limitations

- No solver steps or remote jobs were run for this budget audit.
- Long-run wall times are extrapolations from 200–2000 measured steps.
- No row has complete Ma/lattice/GEMM/checkpoint evidence at the main-anchor Re.
- Independent run-length validation and independent review remain not run/pending.
