# L=120 sharded-AD memory/time scale account

All L=120 per-step times and peak RSS values are parsed from the in-repository
measurement table (`docs/suboff_ad_shard.md`, `TABLE:scaling`); nothing is retyped.
Container calibration: single-process differentiable rollout, fp32 state / fp64 SDF,
GEMM solver, split form, 4 steps, 2 threads (records: `calibration_L12.json`,
`calibration_L24.json`).

## 1. Per-path account (measured L=120 points)

| run | threads | ranks | AD step s | peak RSS GB | node-h/100 steps | bf16 node-h/100 | fits 32 GB domain |
|---|---|---|---|---|---|---|---|
| W1S_t24_w2 | 24 | 2 | 9.93 | 20.4 | 0.5517 | 0.6107 | yes |
| W1S_t24_w4 | 24 | 4 | 7.16 | 10.6 | 0.7956 | 0.8807 | yes |
| W1S_t24_w8 | 24 | 8 | 3.25 | 9.7 | 0.7222 | 0.7995 | yes |
| W1S_t24_w16 | 24 | 16 | 3.96 | 5.0 | 1.7600 | 1.9483 | yes |
| W1S_t24_w16 | 24 | 16 | 2.59 | 5.1 | 1.1511 | 1.2743 | yes |
| W1S_t36_w8 | 36 | 8 | 3.53 | 9.6 | 0.7844 | 0.8684 | yes |
| W1S_t36_w16 | 36 | 16 | 3.31 | 4.9 | 1.4711 | 1.6285 | yes |
| W1S_base_t148_w1 | 148 | 1 | 19.11 | 36.5 | 0.5308 | 0.5876 | NO |
| W4P_t24_w4 | 24 | 4 | 14.88 | 19.5 | 1.6533 | 1.8302 | yes |
| W4P_t24_w8 | 24 | 8 | 12.58 | 13.6 | 2.7956 | 3.0947 | yes |
| W4P_t24_w8 | 24 | 8 | 6.01 | 13.5 | 1.3356 | 1.4785 | yes |
| W4P_t24_w16 | 24 | 16 | 5.57 | 7.0 | 2.4756 | 2.7404 | yes |
| W4P_t24_w16 | 24 | 16 | 5.18 | 7.3 | 2.3022 | 2.5486 | yes |
| W4P_sdf64_t24_w16 | 24 | 16 | 14.77 | 9.6 | 6.5644 | 7.2668 | yes |
| W4P_t24_w16 | 24 | 16 | 7.87 | 7.2 | 3.4978 | 3.8720 | yes |
| W4P_t36_w8 | 36 | 8 | 6.82 | 13.7 | 1.5156 | 1.6777 | yes |
| W4P_t36_w16 | 36 | 16 | 6.15 | 7.3 | 2.7333 | 3.0258 | yes |
| W4P_base_t148_w1 | 148 | 1 | 44.20 | 70.5 | 1.2278 | 1.3592 | NO |
| W4P_base_t148_w1 | 148 | 1 | 26.55 | 70.5 | 0.7375 | 0.8164 | NO |
| W4P_sdf64_base_t148_w1 | 148 | 1 | 33.32 | 77.2 | 0.9256 | 1.0246 | NO |

**Cheapest feasible path:** `W1S_t24_w2` (24 threads/rank, 2 ranks): 9.93 s/AD step, peak RSS 20.4 GB (margin 11.6 GB to the 32 GB domain), **0.5517 node-hours per 100 AD steps** (bf16: 0.6107).

## 2. Memory scaling model

`peak RSS = m0 + m1 / ranks` (least squares on the measured points, per W group):

| group | m0 GB | m1 GB | R^2 | n |
|---|---|---|---|---|
| W1S | 3.75 | 32.83 | 0.9875 | 8 |
| W4P | 3.80 | 68.92 | 0.9952 | 12 |

Overall R^2 = 0.9914 (acceptance: >= 0.9 -> PASS).

## 3. L=12 -> L=120 time extrapolation (container calibration)

| quantity | value |
|---|---|
| N(L=12) | 45,000 |
| N(L=24) | 360,000 (x8.0) |
| N(L=120) by L^3 scaling | 45,000,000 |
| N(L=120) implied by doc row W1S_t24_w2 (fwd_s x MLUPS x 1e6) | 109,664,000 |
| implied / L^3 ratio | 2.44 |
| container MLUPS (2 threads, L=12 forward) | 0.984 |
| doc MLUPS (24 threads/rank, W1S 2 ranks) | 14.9 |
| t(L=120) predicted from L=12 | 12.06 s |
| t(L=120) measured (W1S 2 ranks) | 9.93 s |
| predicted / measured | 1.21 (acceptance: < 2 -> PASS) |
| per-cell time ratio L=12 / L=24 | 1.69 (acceptance: 0.5-2 -> PASS) |

The implied L=120 cell count is 2.4x the pure L^3 extrapolation of the L=12 grid;
the L=120 grid keeps a different aspect ratio than the small grids. The per-step
time prediction uses the doc-implied N, so the size jump is carried by the doc's
own forward time and MLUPS, not by the L^3 assumption.

## 4. L=240 memory prediction (rss ~ N at fixed ranks)

| group | ranks | predicted peak RSS GB | fits 32 GB domain |
|---|---|---|---|
| W1S | 1 | 69.4 | NO |
| W1S | 2 | 36.6 | NO |
| W1S | 4 | 20.2 | yes |
| W1S | 8 | 12.0 | yes |
| W1S | 16 | 7.9 | yes |
| W4P | 1 | 141.6 | NO |
| W4P | 4 | 38.3 | NO |
| W4P | 8 | 21.0 | yes |
| W4P | 16 | 12.4 | yes |

## 5. Reading

* The confirmation run at L=120 is cheapest on the W=1 split path with 2 ranks
  (24 threads/rank): the 2-rank run already reaches 0.96 parallel efficiency, so
  adding ranks buys no node-hour and only adds halo traffic and memory pressure.
* The single-process baselines are cheaper in node-hours but do not fit the 32 GB
  domain (36.5 GB / 70.5 GB peak RSS) and are therefore infeasible there.
* bf16 (wall ratio 1.107x) is not the cheaper path; fp32 is.
* At L=240 only the 8/16-rank W=1 split and 16-rank W=4 packed configurations
  stay inside the 32 GB domain; 2-rank W=1 split and 4-rank W=4 packed do not.

Conclusion wording: deviation + reference-qualification statement only; this account
is a cost basis for the confirmation run, not an engineering-acceptance verdict
(pending independent verification).
