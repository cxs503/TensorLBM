# X358 findings — zero-shared audit of X124 archived-stationarity audit (4 benchmark force histories)

Lane X358 · kind=audit · target=X124 · prereg before run (prereg/X358.json, pivot update 2027-01-01T21:29Z)

## Scope
Zero-shared independent recompute of the protocol §4 fail-closed stationarity gate on the four
`benchmarks/LBM-SUBOFF-BENCH/solver_runs/` force histories (S0-A1, S0-A3, S0-A5, S0-A1-G0),
plus verification of X124's published key numbers. Container-only, pure numpy, zero solver
steps, zero remote jobs. Tool: `tools/suboff_accuracy/x358_archive_stationarity_audit.py`
(re-runnable); machine-readable output: `X358_archive_stationarity_audit.json` (zero hand-copy).

## Gate applied (protocol §4, fail-closed)
warmup ≥ 2 FTT · sampling window ≥ 20% of total · half-window mean diff ≤ 2% ·
no monotonic trend (slope × window ≤ 1%) · CI95 (block means, ≥8 blocks) ≤ 1%.
FTT = streamwise cells / u_in (80/0.06 = 1333.33 steps; 60/0.06 = 1000.0 steps).

## Results (verbatim from JSON)

| run | n | total C_T ≤0 | ct_cv <0 | X124 count | FTT steps | total FTT | warmup FTT | half-diff % | trend % | CI95 % | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0-A1 | 1200 | 637 | 260 | 260 | 1333.33 | 0.9 | 0.0 | 109.66 | 594.88 | 195.10 | insufficient_data |
| S0-A3 | 1200 | 604 | 231 | 231 | 1333.33 | 0.9 | 0.0 | 104.89 | 537.20 | 182.65 | insufficient_data |
| S0-A5 | 1200 | 592 | 134 | 134 | 1333.33 | 0.9 | 0.0 | 100.97 | 493.77 | 173.70 | insufficient_data |
| S0-A1-G0 | 1200 | 628 | 300 | 300 | 1000.0 | 1.2 | 0.0 | 78.36 | 304.68 | 162.80 | insufficient_data |

No C_T reported for any run (all 未定常/数据不足; protocol: only stationary runs yield a C_T).

## Findings (severity-ranked)

### X358-F1 (medium) — X124 "non-positive C_T counts" are mislabeled: they are ct_cv-component negatives, not total C_T
X124's published counts (S0-A1 260, S0-A3 231, S0-A5 134, S0-A1-G0 300) reproduce **exactly**
as the count of `ct_cv < 0` in each archived series — **not** as the count of total
`ct_wall_total ≤ 0`, which is 637 / 604 / 592 / 628. The protocol's reported quantity is the
total force C_T (`ct_wall_total`); the total is non-positive in 49–53% of steps, i.e. the
physical-evidence blocker is **stronger** than X124's label implies. Conclusion unchanged
(0/4 eligible), but the label should read "negative ct_cv-component counts" or report the
total-C_T counts. Reproduction: run the tool; `x124_matches_ct_cv_component_all=true`,
`x124_matches_total_all=false`.

### X358-F2 (confirmed) — 0/4 eligible archived C_T, as X124 claimed
Independent gate application: all four runs fail the warmup ≥ 2 FTT precondition
(warmup_steps=0 in configuration; total flow passes 0.9/0.9/0.9/1.2 FTT). Verdict
`insufficient_data` for 4/4. `n_eligible=0` matches X124's 0/28-eligible claim restricted to
these four benchmark runs.

### X358-F3 (note) — "how many more steps" is the wrong frame for these archives
The linear trend-extrapolation extra-steps estimate is degenerate (null) for all four: the
windows sit in the initial-transient regime (trend 305–595% of mean per window), so extending
the same trajectory is not a valid salvage path. The salvage requirement is a **re-run** with
warmup ≥ 2 FTT (min 2667 steps for the 80-cell domain, 2000 for the 60-cell domain) from a
converged initial state, **and** resolution of the non-positive total-C_T blocker first.

## Disposition
X124's conclusion (0/4 benchmark archives eligible; physical-evidence blocker) is **confirmed**
by zero-shared recompute. One labeling defect found (X358-F1): the "non-positive C_T" counts
are ct_cv-component negatives; total-C_T non-positivity is larger. Recommend X124 (or a
follow-up) correct the label. Not a conclusion-changing defect.

## Checks not run
- X124's sail/AMR/Re1000 run units (24 of 28) — not present in this repo's archive; out of scope.
- Flow-solver execution, remote compute, AFF-1 experimental accuracy comparison.
- Independent human review (待独立复核).

## Stationarity triple status
All four runs: 未定常 (insufficient_data). No C_T reported.
