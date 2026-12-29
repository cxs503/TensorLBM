# X112 - split-sample CI95 gate for SUBOFF stationarity

## Problem contract

X107 reproduced X100's corrected interval but showed that selecting reports with an effective block count estimated from the same blocks reduces conditional coverage. X112 asks whether a disjoint calibration/evaluation split removes that selection bias while retaining a deployable 1% CI95 gate.

## Method

The first 25% of block means (minimum four blocks) are reserved for calibration. A bias-corrected lag-1 autocorrelation from that segment defines the estimated effective block count of the remaining evaluation segment. The evaluation interval is a Newey-West Bartlett HAC Student-t CI95 with bandwidth `floor(n_eval**(1/3))`; it never reuses calibration blocks. The same X107 AR(1) seeds and 12,000 trials per seed reproduce the baseline before the split-sample comparison.

## Results

- X107 aggregate cells reproduced: **24/24**; maximum absolute difference **0**.
- Oracle cells with true evaluation `n_eff >= 9`: **6**; minimum split-sample conditional coverage **0.860488**.
- X107 failure cells restored: **0/0**.
- Maximum absolute split-sample selection deficit: **0.001968** (gate 0.02).
- Maximum 8% drift acceptance: **0.000125** (gate 0.10).

| n | phi | true eval n_eff | X107 selected coverage | X112 selected coverage | improvement | X112 selected fraction | X112 CI95 median % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.00 | 12.000 | 0.958225 | 0.899801 | -0.058424 | 0.739917 | 0.517335 |
| 32 | 0.00 | 24.000 | 0.962701 | 0.923379 | -0.039322 | 0.870083 | 0.382199 |
| 32 | 0.25 | 14.400 | 0.934341 | 0.885628 | -0.048713 | 0.732500 | 0.435318 |
| 64 | 0.00 | 48.000 | 0.957972 | 0.928903 | -0.029069 | 0.993944 | 0.271426 |
| 64 | 0.25 | 28.800 | 0.941389 | 0.903651 | -0.037738 | 0.953417 | 0.322714 |
| 64 | 0.50 | 16.000 | 0.935974 | 0.860488 | -0.075486 | 0.774722 | 0.375924 |

## Drift rejection

Acceptance requires the estimated-effective-block gate, HAC CI95 <= 1%, evaluation half-window difference <= 2%, and full-window trend <= 1%.

| n | phi | 2% drift accept | 4% drift accept | 8% drift accept |
|---:|---:|---:|---:|---:|
| 16 | 0.00 | 0.201875 | 0.011000 | 0.000000 |
| 16 | 0.25 | 0.182750 | 0.019375 | 0.000000 |
| 16 | 0.50 | 0.172125 | 0.031125 | 0.000000 |
| 16 | 0.75 | 0.150375 | 0.028000 | 0.000125 |
| 16 | 0.90 | 0.133625 | 0.015750 | 0.000000 |
| 32 | 0.00 | 0.185500 | 0.001500 | 0.000000 |
| 32 | 0.25 | 0.193875 | 0.006250 | 0.000000 |
| 32 | 0.50 | 0.168625 | 0.011375 | 0.000000 |
| 32 | 0.75 | 0.125375 | 0.023000 | 0.000000 |
| 32 | 0.90 | 0.097625 | 0.016000 | 0.000000 |
| 64 | 0.00 | 0.150750 | 0.000125 | 0.000000 |
| 64 | 0.25 | 0.199750 | 0.000500 | 0.000000 |
| 64 | 0.50 | 0.192625 | 0.003375 | 0.000000 |
| 64 | 0.75 | 0.133625 | 0.015750 | 0.000000 |
| 64 | 0.90 | 0.090000 | 0.015250 | 0.000000 |

## Severity-ranked findings

1. **Deployment repair.** The split-sample HAC gate has 3 coverage failures across 6 oracle cells and restores 0/0 X107 failures.
2. **Selection bias control.** The maximum absolute selected-versus-unconditional HAC coverage difference is 0.001968, below the pre-registered 0.02 gate.
3. **Drift guard.** The worst 8% drift acceptance is 0.000125; 0 cells exceed the pre-registered 0.10 gate.

## Checks and limitations

- `--check` recomputes all stationary and drift seed rows, aggregates, the X107 comparison, summary, source hashes, row hashes, and the pre-registration snapshot.
- The process model is Gaussian AR(1) at block level. Heavy tails, changepoints, nonstationary variance, and solver-specific force spectra are outside this experiment.
- No flow-solver step, physical C_T, grid-convergence study, experimental comparison, remote job, or GPU job is run. The 3% physical-accuracy question is not applicable.
- Same-executor limitation: independent review remains pending.

## Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x112_split_sample_ci95.py --check
PYTHONPATH=src pytest -q tools/suboff_accuracy/x112_test_split_sample_ci95.py
```

Disposition: **request_changes**. Status: pending independent review.
