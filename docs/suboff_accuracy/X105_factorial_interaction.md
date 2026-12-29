# X105 — factorial interaction audit of SUBOFF drag sensitivities

## Scope and decision

The decision is whether one-at-a-time (OAT) drag-sensitivity main effects remain additive when `u_in`, `re`, `eps`, and `r_over_l` change together. The alternative is that pairwise interactions are large enough to invalidate a first-order error budget or optimization ranking. The experiment uses the production D3Q19 fast path and only total force.

All 50 runs are deterministic container micro-smokes: 32 full-factorial corners, 16 one-factor controls, and 2 baselines. Every run has 60 steps, zero warm-up, and less than 0.053 flow-through; every run is therefore reported as `not_stationary`. No physical C_T or experimental-accuracy claim is made.

## Predeclared design

- Hypothesis: at `h=5%`, the log-C_T response is additive to first order.
- Falsification gate: for each length/window, `max_ij |I_ij| / max(|b_i|,|b_j|) <= 0.10`.
- Factors: `u_in`, `re`, `eps`, `r_over_l`; complete 2^4 design at L=12 and L=20.
- Response: `log(ct_window_mean)` for `last1`, `tail20`, and `tail50`.
- Main effect: coded half-difference `b_i`; interaction: four-corner coefficient `I_ij`.
- Control requirement: 2 baselines and 16 one-factor runs must reproduce the X56 h=5% force histories bitwise.
- Stopping rule: fixed 50 runs; no threshold was changed after inspecting results.

## Method

Each coded corner maps to the same `SuboffFastConfig` convention as X56: BGK collision, soft SDF wall band, uniform initial field, P=1, 2 threads, dense force logging, and the X19 variant-aware wetted-area denominator. The full factorial estimates all four main effects and all six pairwise interactions in one model. A separate first-order residual measures the joint-corner error that an OAT additive prediction would make.

## Run accounting and controls

| Quantity | Value |
|---|---:|
| Total runs | 50 |
| Full-factorial corners | 32 |
| One-factor controls | 16 |
| Baselines | 2 |
| Finite runs | 50/50 |
| Not-stationary runs | 50/50 |
| Bitwise-identical controls | 18/18 |
| Maximum control force difference | 0.0e+00 |
| Summed run wall time | 305.927822 s |

## Main effects

Values below are slopes `b_i/h`, directly comparable with the X56 OAT central log elasticities. The ranking is identical in all six length/window groups: `eps > u_in > r_over_l > re` by absolute slope.

| L | window | u_in | re | eps | r_over_l | ranking |
|---:|---|---:|---:|---:|---:|---|
| 12 | last1 | -0.930431005 | -0.019825956 | 2.289864540 | -0.821991620 | eps > u_in > r_over_l > re |
| 12 | tail20 | -0.922236520 | -0.020062561 | 2.330525412 | -0.834334732 | eps > u_in > r_over_l > re |
| 12 | tail50 | -0.943353038 | -0.017278345 | 2.299149013 | -0.821330449 | eps > u_in > r_over_l > re |
| 20 | last1 | -0.912420340 | -0.047628644 | 1.982973668 | -0.748117263 | eps > u_in > r_over_l > re |
| 20 | tail20 | -0.925303561 | -0.037381952 | 1.981630919 | -0.749309313 | eps > u_in > r_over_l > re |
| 20 | tail50 | -0.938569905 | -0.031927139 | 2.019512744 | -0.745295651 | eps > u_in > r_over_l > re |

## Pairwise interactions

| L | window | max pair | max ratio | first-order max joint error | full-model max residual | gate |
|---:|---|---|---:|---:|---:|:---:|
| 12 | last1 | eps*r_over_l | 0.009769187 | 0.143228% | 0.003326% | PASS |
| 12 | tail20 | eps*r_over_l | 0.008658725 | 0.142047% | 0.002819% | PASS |
| 12 | tail50 | eps*r_over_l | 0.006455083 | 0.109526% | 0.001881% | PASS |
| 20 | last1 | eps*r_over_l | 0.019353095 | 0.265729% | 0.007115% | PASS |
| 20 | tail20 | eps*r_over_l | 0.016567467 | 0.222168% | 0.005760% | PASS |
| 20 | tail50 | eps*r_over_l | 0.007769973 | 0.132272% | 0.002421% | PASS |

The largest interaction ratio is **0.019353095** (1.9353%) at `L20:last1`, below the frozen 0.10 gate. The first-order additive model misses at most **0.265729%** at a joint corner; adding all pairwise terms reduces the maximum residual to **0.007115%**.

## Consistency with X56 OAT elasticities

All 24 factorial main-effect slopes were compared with the corresponding X56 h=5% OAT central elasticities. Maximum absolute difference: **0.004489677**; maximum relative difference: **0.019843573**. The largest relative difference belongs to the small `re` effect and does not change the ranking.

## Verdict

- Interaction gates: 6/6 PASS.
- Hypothesis status: **supported**.
- Evidence acceptance: **True**.
- Decision: within this transient micro-smoke and the declared 5% coded perturbation, OAT main effects are sufficiently additive for a first-order diagnostic error budget. This is not a stationarity, grid-convergence, or physical-accuracy result.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x105_factorial_interaction.py --run
PYTHONPATH=src:. python3 tools/suboff_accuracy/x105_factorial_interaction.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x105_test_factorial_interaction.py
```

## Limitations

- Every run is far below one flow-through and fails all three stationarity requirements; C_T is null in the ledger.
- The result applies only to the production soft-band fast path at L=12/20, Re=1000, 60 steps, and the three declared tail windows.
- No pressure/friction split, wall-model accuracy claim, grid-convergence claim, or comparison with the experimental anchor is made.
- No field cloud is produced because this audit retains dense total-force histories only; the result figure therefore compares sensitivity slopes and interaction ratios instead.
- Status: pending independent review.
