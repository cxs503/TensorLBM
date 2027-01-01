# X331 — unified fail-closed re-review of archived SUBOFF force histories

Gate: X59 fail-closed (protocol section 4); extension: X124 structural lower bound. min_blocks=8, min_warmup_ftt=2.0, min_window_fraction=0.2.

## Summary

- total series: **18** (primary solver runs 4, sail-resistance samples 14)
- assessable by the 8-FTT-block gate: **4**
- stationary: **0**
- salvageable as-is: **0**

## Primary solver runs (dense series)

| run | steps | warmup | FTT steps | warmup_ftt | blocks | CI95 % | drift % | trend % | verdict | add. steps (LB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| S0-A1-G0 | 1200 | 600 | 1000.0 | 0.600 | 0 | n/a | 18.5 | 80.7 | not_stationary | 8800 |
| S0-A1 | 1200 | 600 | 1333.3 | 0.450 | 0 | n/a | 22.4 | 15.4 | not_stationary | 12134 |
| S0-A3 | 1200 | 600 | 1333.3 | 0.450 | 0 | n/a | 25 | 183 | not_stationary | 12134 |
| S0-A5 | 1200 | 600 | 1333.3 | 0.450 | 0 | n/a | 90.8 | 261 | not_stationary | 12134 |

## Sail-resistance anchor samples (sparse, not assessable)

| run | samples | steps span | gap | ct mean | ct min | ct max | verdict |
|---|---:|---|---|---:|---:|---:|---|
| matched_re120_u0.050 | 3 | 100-300 | 100 | 1.58999 | 1.43112 | 1.8038 | not_assessable |
| matched_re120_u0.060 | 3 | 100-300 | 100 | 1.24635 | 1.13025 | 1.40306 | not_assessable |
| matched_re120_u0.070 | 3 | 100-300 | 100 | 1.01665 | 0.927871 | 1.13679 | not_assessable |
| matched_u_0.050 | 3 | 100-300 | 100 | 3.30494 | 2.82852 | 3.91569 | not_assessable |
| matched_u_0.065 | 3 | 100-300 | 100 | 2.32355 | 1.99863 | 2.74498 | not_assessable |
| matched_u_0.080 | 3 | 100-300 | 100 | 1.76245 | 1.52599 | 2.07248 | not_assessable |
| replay_tau_0.50036 | 3 | 100-300 | 100 | 6.70451 | 6.1181 | 7.37714 | not_assessable |
| replay_tau_1.00000 | 3 | 100-300 | 100 | 0.959369 | 0.918895 | 1.01481 | not_assessable |
| replay_tau_1.50000 | 3 | 100-300 | 100 | 0.788918 | 0.772357 | 0.812726 | not_assessable |
| replay_tau_4.00000 | 3 | 100-300 | 100 | 0.457128 | 0.451722 | 0.459995 | not_assessable |
| L128 | 12 | 100-1200 | 100 | 6.10616 | 5.42888 | 7.66822 | not_assessable |
| L160 | 12 | 100-1200 | 100 | 6.5187 | 5.87759 | 8.13427 | not_assessable |
| L64 | 2 | 100-200 | 100 | 7.43493 | 7.00813 | 7.86172 | not_assessable |
| L96 | 8 | 100-800 | 100 | 5.88933 | 5.13961 | 7.37714 | not_assessable |

## Salvage conclusion

No archived SUBOFF force history is stationary under the frozen X59 gate, so **none can be reused as-is** for the SP1 confirmation computation.  Every primary run fails the warmup precondition (warmup_ftt < 2) and/or the 8-complete-FTT-block requirement; the table above gives the exact X124 lower-bound additional steps each would need.  The sail-resistance samples are sparse (2-12 points, 100-step spacing) and carry no flow-through metadata, so they are not assessable by the gate.

Limits: structural gate verdicts only; no physical C_T accuracy, grid-convergence, or engineering-acceptance claim.  Pending independent review.
