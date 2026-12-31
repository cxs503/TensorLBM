# Independent audit of the L=120 sharded-AD scale account

Audited artifact: `docs/theme-adapp-1231-0914-99/scale_account.json`; raw sources: `docs/suboff_ad_shard.md::TABLE:scaling` (20 rows), `calibration_L12.json`, `calibration_L24.json`.
Every number below is injected from `audit_results.json` by
`tools/theme_adapp_1231_1424_90_scale_ledger_audit.py`; the audited tool was not imported.

Disposition: **request changes**.  The committed numbers reproduce exactly, but the
decisions drawn from them do not hold: 8 findings, 4 high / 3 medium / 1 low.

## 1. What reproduces

| check | value |
|---|---|
| 20 rows re-parsed from TABLE:scaling | 20 |
| max relative difference over all per-path fields | 0.000e+00 |
| memory fit (W1S/W4P m0, m1, R^2, residuals, overall R^2) | identical |
| t120 prediction recomputed | 12.056466 s vs artifact 12.056466 s (rel 0.000e+00) |
| container 2-thread MLUPS recomputed | 0.983686 vs artifact 0.983686 |

## 2. Finding A1 - L=240 memory prediction scaling factor

The artifact predicts `peak RSS = m0 + f * m1 / ranks`.  Back-solving `f` from its own
L=240 table gives `f` in [2.000000, 2.000000] (both groups), i.e. `f = 2`.
The same file uses `N ~ L^3`: `n24 / n12 = 8.0` for a factor-2 length step, and the
grid law it applies to L=12 -> L=120 is `(L'/L)^3`.  For L=120 -> L=240 that law gives `f = 8.0`.

| group | ranks | artifact GB | L^3 GB | ratio | artifact fits | L^3 fits |
|---|---|---|---|---|---|---|
| W1S | 1 | 69.41 | 266.40 | 3.84 | NO | NO |
| W1S | 2 | 36.58 | 135.07 | 3.69 | NO | NO |
| W1S | 4 | 20.16 | 69.41 | 3.44 | yes | NO |
| W1S | 8 | 11.96 | 36.58 | 3.06 | yes | NO |
| W1S | 16 | 7.85 | 20.16 | 2.57 | yes | yes |
| W4P | 1 | 141.63 | 555.12 | 3.92 | NO | NO |
| W4P | 4 | 38.25 | 141.63 | 3.70 | NO | NO |
| W4P | 8 | 21.02 | 72.71 | 3.46 | yes | NO |
| W4P | 16 | 12.41 | 38.25 | 3.08 | yes | NO |

Rows whose feasibility flips under the file's own cell-count law: 4.
* W1S ranks=4: artifact 20.16 GB (fits) -> l3 69.41 GB (NO)
* W1S ranks=8: artifact 11.96 GB (fits) -> l3 36.58 GB (NO)
* W4P ranks=8: artifact 21.02 GB (fits) -> l3 72.71 GB (NO)
* W4P ranks=16: artifact 12.41 GB (fits) -> l3 38.25 GB (NO)

The sentence in the artifact markdown that states which L=240 configurations stay inside
the 32 GB domain is present: `True`.

The same document carries measured L=240 runs (`TABLE:l240`, 2 numeric rows, 3 out-of-memory rows).
Its section 6 states 8 ranks need ~32 GB per domain and were killed, and that the packed
W=4 window needs ~34 GB per rank: both match the L^3 prediction and contradict the artifact.


| L=240 measurement | value |
|---|---|
| cells stated by the document (L=120 / L=240) | 45.7 M / 366.0 M |
| stated n240 / n120 | 8.01 |
| measured peak RSS, W=1 16 ranks | 21.5 GB |
| artifact L=240 prediction, W=1 16 ranks | 7.85 GB (measured/artifact 2.74) |
| L^3 prediction, W=1 16 ranks | 20.16 GB (measured/pred 1.07) |

Findings A8 - cell count chain of the time extrapolation:

| quantity | value |
|---|---|
| cells stated for L=120 | 45.7 M |
| `fwd_step_s * MLUPS * 1e6` | 45.8 M (ratio to stated 1.002) |
| `forward_s * MLUPS * 1e6` (artifact) | 109.7 M (ratio to stated 2.400) |
| `forward_s / fwd_step_s` of the predicted row | 2.395 |
| L^3 from the L=12 grid | 45.0 M (ratio to stated 0.985) |

## 3. Finding A2 - resource unit

The measurement node has 16 memory domains (`docs/suboff_ad_shard.md` section 5) and the
launcher binds one process per rank to one domain (`numactl --cpunodebind=<d> --membind=<d>`,
section 1), so one rank is one domain, not one node.  The artifact computes
`node_hours = ranks * 100 * t / 3600`, i.e. it counts one rank as one whole node.

| cost unit | cheapest feasible run | cost per 100 AD steps |
|---|---|---|
| domain-hours (occupied domains x t / 3600) | W1S_t24_w2 | 0.5517 |
| whole-node hours (one 16-domain node occupied) | W1S_t24_w16 | 0.0719 |
| thread-hours | W1S_t24_w2 | 13.2400 |
| artifact verdict (rank x time, one rank = one node) | W1S_t24_w2 | 0.5517 |

Ratio artifact verdict / whole-node cheapest: 7.67.

## 4. Finding A3 - single-process baseline exclusion

| run | job | domains | peak RSS GB | RSS per domain GB | fits 32 GB per domain | domain-hours/100 |
|---|---|---|---|---|---|---|
| W1S_base_t148_w1 | p1r | 4 | 36.5 | 9.12 | yes | 2.123 |
| W4P_base_t148_w1 | p1p | 4 | 70.5 | 17.62 | yes | 4.911 |
| W4P_base_t148_w1 | p1q | 4 | 70.5 | 17.62 | yes | 2.950 |
| W4P_sdf64_base_t148_w1 | p1s | 4 | 77.2 | 19.30 | yes | 3.702 |

With the baselines charged for the four domains they bind, the cheapest feasible row in the
domain-hour unit is `W1S_t24_w2`.

## 5. Finding A4 - feasibility basis, repeats, co-tenant load

| run | job | peak RSS GB | recorded min free GB | over free GB | node load before |
|---|---|---|---|---|---|
| W1S_base_t148_w1 | p1r | 36.5 | 25.4 | +11.1 | 10.3 |
| W4P_t24_w16 | p1u | 7.2 | 6.0 | +1.2 | 7.5 |
| W4P_base_t148_w1 | p1p | 70.5 | 23.8 | +46.7 | 26.2 |
| W4P_base_t148_w1 | p1q | 70.5 | 25.4 | +45.1 | 6.0 |
| W4P_sdf64_base_t148_w1 | p1s | 77.2 | 24.0 | +53.2 | 7.1 |

| run | threads | ranks | n | AD step s | spread | jobs | loads |
|---|---|---|---|---|---|---|---|
| W1S_t24_w16 | 24 | 16 | 2 | 3.96, 2.59 | 1.53x | p1r, p1u | 10.3, 7.5 |
| W4P_base_t148_w1 | 148 | 1 | 2 | 44.20, 26.55 | 1.66x | p1p, p1q | 26.2, 6.0 |
| W4P_t24_w16 | 24 | 16 | 3 | 5.57, 5.18, 7.87 | 1.52x | p1p, p1q, p1u | 26.2, 6.0, 7.5 |
| W4P_t24_w8 | 24 | 8 | 2 | 12.58, 6.01 | 2.09x | p1p, p1q | 26.2, 6.0 |

Rows measured with node load above 20 before the run: 3.

## 6. Finding A5 - memory fit quality on the regime it is used for

| basis | W1S m0 | W1S m1 | W1S R^2 | W1S n | W4P m0 | W4P m1 | W4P R^2 | W4P n |
|---|---|---|---|---|---|---|---|---|
| artifact_basis | 3.748 | 32.831 | 0.9875 | 8 | 3.795 | 68.916 | 0.9952 | 12 |
| no_single_rank_baselines | 3.687 | 33.258 | 0.9431 | 7 | 3.987 | 67.000 | 0.9210 | 9 |
| no_sdf64_rows | 3.748 | 32.831 | 0.9875 | 8 | 3.830 | 66.712 | 0.9983 | 10 |
| dedup_repeats | 3.932 | 32.576 | 0.9873 | 7 | 3.829 | 69.911 | 0.9946 | 8 |
| no_baseline_and_no_sdf64 | 3.687 | 33.258 | 0.9431 | 7 | 3.560 | 69.280 | 0.9361 | 8 |

L=240 prediction (factor 8) spread across the five fit bases:

| config | min GB | max GB | spread GB | spread | fits all bases |
|---|---|---|---|---|---|
| W1S_rank1 | 264.54 | 269.75 | 5.21 | 2.0% | NO |
| W1S_rank16 | 20.16 | 20.32 | 0.15 | 0.8% | yes |
| W1S_rank2 | 134.24 | 136.72 | 2.48 | 1.9% | NO |
| W1S_rank4 | 69.08 | 70.20 | 1.12 | 1.6% | NO |
| W1S_rank8 | 36.51 | 36.94 | 0.44 | 1.2% | NO |
| W4P_rank1 | 537.53 | 563.12 | 25.59 | 4.8% | NO |
| W4P_rank16 | 37.19 | 38.78 | 1.60 | 4.3% | NO |
| W4P_rank4 | 137.25 | 143.65 | 6.40 | 4.7% | NO |
| W4P_rank8 | 70.54 | 73.74 | 3.20 | 4.5% | NO |

## 7. Finding A6 - time extrapolation independence

| quantity | value |
|---|---|
| N(L=120) implied by the predicted row `fwd_s * MLUPS * 1e6` | 109664000 |
| N(L=120) from the file's own L^3 law on the L=12 grid | 45000000 |
| implied / L^3 | 2.437 |
| t120 predicted (implied N) | 12.056 s |
| t120 predicted (L^3 N) | 4.947 s |
| t120 measured | 9.930 s |
| pred/meas (implied N) | 1.214 |
| pred/meas (L^3 N) | 0.498 |
| AD/forward per-step ratio, container | 1.638 |
| AD/forward per-step ratio, measured L=120 | 3.231 |
| cell-count factor over (implied / L^3) | 2.437 |
| AD/forward factor under (measured / container) | 1.973 |
| net of the two factors | 1.235 |
| observed pred/meas | 1.214 |
| gap between net and observed | 1.75% |

The prediction re-uses the predicted row's own forward MLUPS and compares against its own
measured AD step, so the check is a consistency identity of the container AD/forward ratio
scaled by the cell count; it is not an independent second measurement.

## 8. Sensitivity of the cheapest-feasible verdict

| variation | cheapest run | domain-hours/100 |
|---|---|---|
| all_rows_domain_hours | W1S_t24_w2 | 0.5517 |
| repeat_slowest | W1S_t24_w2 | 0.5517 |
| repeat_fastest | W1S_t24_w2 | 0.5517 |
| drop_load_gt_20 | W1S_t24_w2 | 0.5517 |
| feasible_by_measured_free | W1S_t24_w2 | 0.5517 |
| no_sdf64_rows | W1S_t24_w2 | 0.5517 |

Whole-node unit (metric change, not a row filter): `W1S_t24_w16`, 0.0719 node-hours/100.

## 9. Findings, severity ranked

* **A1 (high)** L=240 memory prediction scales the rank-dependent term by 2, but the same document measures 366 M cells = 8 x 45.7 M
  * impact: Contradicted by the document's own L=240 measurements: W1S 16 ranks peaked at 21.5 GB (artifact 7.85 GB, L^3 20.16 GB), 8 ranks were killed by the out-of-memory killer (artifact says 11.96 GB fits), and the packed W=4 window needs about 34 GB per rank (artifact says 12.41 GB fits); 4 of the 9 predicted rows flip.
* **A2 (high)** Resource unit is rank x time labelled node-hours, but 16 ranks fit one node (one rank = one memory domain)
  * impact: The cost basis of the confirmation run; under whole-node allocation a 7.7x cheaper configuration exists.
* **A3 (high)** Single-process baselines are excluded as 'does not fit the 32 GB domain' although they are bound to four domains (128 GB)
  * impact: The exclusion reason is wrong; the cheapest baseline row is cheaper than the chosen path in the artifact's own unit (rank x time), so the verdict depends on a mis-applied feasibility rule.
* **A8 (high)** The L=120 cell count 'implied by the doc' multiplies the per-AD-step forward time by MLUPS: 2.4x inflated
  * impact: The document states 45.7 M cells and forward_step_s x MLUPS x 1e6 gives 45.79 M, within 0% of it, so the 'implied / L^3 = 2.44 aspect ratio' reading is a column mix-up (forward_s / fwd_step_s = 2.40); the t120 chain inherits the 2.4x error and cancels it against the AD/forward ratio.
* **A4 (medium)** Feasibility uses the nominal 32 GB quota and ignores the measured free-memory column of the same table
  * impact: At least one row the artifact lists as feasible ran with peak RSS above the free memory recorded on the tightest domain before the run.
* **A5 (medium)** Memory fit R^2 is driven by the single-rank baselines and mixes two SDF precisions and repeated runs
  * impact: R^2 stays above 0.9 on every single fit basis (worst 0.9210, W4P without baselines), so the gate is not gamed; what the gate does not show is the extrapolation spread: the L=240 prediction moves by up to 4.8% across fit bases (25.59 GB on W1S rank 16).
* **A6 (medium)** Time-extrapolation check is not independent: it re-uses the predicted run's own forward MLUPS and its own measured AD step
  * impact: pred/meas = 1.214 is the product of two opposing ~2x errors that cancel: the implied cell count is 2.437x the file's own L^3 law (over) and the production AD/forward ratio 3.231 is 1.973x the container one (under), net 1.235 (gap 1.75%); under N ~ L^3 alone the chain predicts 4.95 s (pred/meas 0.498).
* **A7 (low)** Reported 'parallel efficiency 0.96' compares 48 shard threads against a 148-thread single-process baseline
  * impact: The stated reason ('0.96 efficiency, adding ranks buys no node-hour') is a thread-count-normalised statement, not a parallel efficiency.

## 10. Disposition

Request changes.  Row parsing, node-hour arithmetic, the per-group least-squares fit and
the t120 chain reproduce the committed numbers to the reported tolerance, so the artifact
is internally reproducible; the defects are in what it decides: the L=240 memory prediction
uses a scaling factor inconsistent with the file's own cell-count law (A1), the cost unit
mixes ranks and nodes while the measurement node packs 16 domains (A2), the single-process
baselines are excluded by a memory ceiling that does not apply to their four-domain binding
(A3), and the feasibility test ignores the measured free-memory column (A4).  The
`cheapest feasible` verdict for L=120 is stable under repeat / load / free-memory variations
in the domain-hour unit, and changes by a factor 7.67 under whole-node occupancy.

## 11. Remediation

* A1: scale the rank-dependent term with the cell-count ratio the document itself states
  (45.7 M -> 366 M cells, x8), or make the factor an explicit argument with the grid law
  quoted next to it; regenerate the L=240 table.
* A2: name the cost unit and report both: domain-hours (occupied domains x time) and
  whole-node hours (16-domain node occupied); the verdict must be read against the
  allocation model of the confirmation run.
* A3: exclude the single-process baselines on cost (they occupy four domains) instead of on
  a per-domain memory ceiling that does not apply to their binding.
* A4: test feasibility against min(32 GB quota, measured free memory per domain) and state
  the guaranteed memory of the allocation.
* A6/A8: take the cell count from the per-forward-step column (`fwd_step_s * MLUPS * 1e6`,
  which reproduces the stated 45.7 M) and validate the time chain on a row other than the
  one that supplies its MLUPS.
* A7: normalise the speed-up by thread count, not by rank count.

Scope limits: no new measurement was run; all conclusions are arithmetic on the committed
table and the two container calibration records.  No engineering-acceptance wording is
implied; the confirmation-run cost decision remains with the pre-registered scene owner.

