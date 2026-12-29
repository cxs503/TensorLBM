# X89 - finite-difference truncation audit

## Scope and method

- Replayed **100** archived X56 micro-runs; no solver step or remote job was used.
- Recomputed **126/126** central log elasticities and validated every dense force window.
- Fit `E(h)=E0+a*h^2` separately for 2 lengths x 3 windows x 7 parameters (42 groups).
- Compared Richardson limits from 1%/5% and 5%/10% step pairs.
- All source runs are non-stationary; every elasticity is diagnostic, not a valid physical C_T sensitivity.

## Reproduction

- Maximum published-elasticity relative difference: **0.000e+00**.
- Maximum point-lineage relative difference: **0.000e+00**.
- Maximum raw-force-window relative difference: **0.000e+00**.

## Predeclared hypothesis checks

| Check | Result | Key number |
|---|---|---:|
| H0 exact reproduction | yes | 0.000e+00 |
| H1 quadratic step response | no | 15/42 orders in [1.5,2.5] |
| H2 Richardson consistency | yes | 39/42 <=2% |
| H3 eps rank after extrapolation | yes | 6/6 rank 1 |

H1 is falsified by the observed-order count gate (15/42, required >=30/42); its predeclared magnitude gates pass (median 0.00626374, P90 0.0115405).

## Truncation and extrapolation summary

| Metric | Median | P90 | Max |
|---|---:|---:|---:|
| Relative shift from h=10% to fitted h->0 | 0.00626374 | 0.0115405 | 0.0442741 |
| Adjacent Richardson relative disagreement | 0.000946243 | 0.013643 | 0.0324474 |

- Observed order: numeric in 34/42 groups; median 1.57876, range [0.0748409, 2.6232].
- Quadratic-sign consistency: 11/42 groups.

## Parameter decision table

| Parameter | Median abs E0 | Median h=10% shift | Median Richardson disagreement | Extrapolated rank range |
|---|---:|---:|---:|---:|
| eps | 2.15492 | 0.00384755 | 0.000571698 | 1..1 |
| u_in | 0.92784 | 0.00381495 | 0.000291233 | 2..2 |
| r_over_l | 0.783237 | 0.00706389 | 0.000348851 | 3..3 |
| l_over_d_mult | 0.424938 | 0.0200235 | 0.0158754 | 4..4 |
| stern_len_mult | 0.10453 | 0.00705018 | 0.00204259 | 5..5 |
| nose_len_mult | 0.0392183 | 0.00217253 | 0.000812459 | 6..7 |
| re | 0.0255827 | 0.00950533 | 0.00230563 | 6..7 |

## Ranking stability

| Estimator | eps rank-1 groups | eps worst rank | Changed order entries vs h=1% |
|---|---:|---:|---:|
| h0.01 | 6/6 | 1 | 0 |
| h0.05 | 6/6 | 1 | 0 |
| h0.1 | 6/6 | 1 | 2 |
| h2_fit | 6/6 | 1 | 0 |

## Interpretation limits

- The audit separates step-size truncation only within the archived 60-step transients; it does not remove transient, window, voxel-geometry, or model-form uncertainty.
- A three-level observed order is identifiable only when successive differences have the same sign and lie below the p=0 difference-ratio limit.
- Richardson agreement supports an O(h^2) diagnostic; it does not establish stationarity or agreement with the experimental anchor.

## Reproduction commands

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x89_suboff_fd_truncation.py --out docs/suboff_accuracy/X89_suboff_fd_truncation.json --md docs/suboff_accuracy/X89_suboff_fd_truncation.md
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x89_suboff_fd_truncation.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x89_suboff_test_fd_truncation.py
```

Status: pending independent review.
