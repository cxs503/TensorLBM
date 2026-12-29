# SUBOFF H1 — eight-level nested block-AMR claim

**HONEST-FAIL — the eight-total-level ~1e7-cell claim is falsified under the repository rules; no valid GPU C_T(depth) curve was obtained because nested frontend probes failed during startup.**

## 1. Case and frozen decision rule

The object is the SUBOFF bare hull AFF-1, model length 4.356 m. The frozen main anchor is Re = 1.1647e7 with C_T_exp = 0.003142. The normalization is `C_T = R_T / (0.5 rho V^2 S_wetted)` with experimental wetted area 5.998 m², rho = 1000 kg/m³, and nu = 1.139e-6 m²/s. Only total resistance is judged.

The claim's eight layers are interpreted as eight total hierarchy levels: the root plus seven 2:1 refinements, giving ratio 128. Refinement depth 8 (nine total levels, ratio 256) is also tabulated to remove ambiguity. The combined claim is supported only if the eight-total-level plan fits in about 1e7 allocated cells under the repository rules and the deepest stationary point is within 5% of C_T_exp with monotonic convergence. Statistical stationarity requires warmup ≥ 2 flow-through times, sampling ≥ 20% of all steps, half-window mean difference ≤ 2%, linear trend ≤ 1%, and an eight-block 95% confidence interval ≤ 1%.

## 2. Method and preregistration

The cell account uses the production `plan_suboff_static_amr` and `plan_nested_suboff_static_amr` planners with ratio 2 and one ghost cell. Minimum legal margins (2 parent cells, zero wake) give a lower bound; budget-oriented L=60 margins are 4/50, 4/6, and 3/7. These are an adaptation for this probe, not a pre-existing grid-convergence sequence. Deep nonzero extents are computed from the same float32 CAD axial-profile and radial-disk predicates as the mask, without materialising enormous 3-D arrays. The first three levels were checked against exact mask regeneration. PR #3906 is a two-level D3Q19 block-AMR prototype, not an eight-level SUBOFF validation; the deepest existing SUBOFF frontend script builds four total levels.

The planned GPU ladder holds L=60, Re, numerics, wall treatment, and sampling protocol fixed across refinement depths 2 and 3 (three and four total levels), with 10000 steps, 4000 warmup steps, and 6000 sampled steps. The prediction and run plan were registered before remote execution. No valid physical ladder point was produced: controlled probes failed with non-finite populations during startup, including at Re=1e5 and across L=20/30/40/50/60 at fixed lattice viscosity. Independent review remains pending.

## 3. Cell account

### Minimum-margin lower bounds

| L (cells) | depth | cumulative ratio | level cells | cumulative cells | fine shape (z,y,x) | buffer (fine cells) | delta/dx | one-cell shell cells |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 60 | 1 | 2 | 76,032 | 1,156,032 | 22×22×130 | 4 | 2.76 | 4546.98 |
| 60 | 2 | 4 | 403,200 | 1,559,232 | 38×38×250 | 4 | 5.52 | 18187.9 |
| 60 | 3 | 8 | 2,275,008 | 3,834,240 | 66×66×490 | 4 | 11.04 | 72751.7 |
| 60 | 4 | 16 | 14,945,472 | 18,779,712 | 122×122×970 | 4 | 22.08 | 291007 |
| 60 | 5 | 32 | 107,604,672 | 126,384,384 | 234×234×1930 | 4 | 44.16 | 1.16403e+06 |
| 60 | 6 | 64 | 815,083,200 | 941,467,584 | 458×458×3850 | 4 | 88.32 | 4.65611e+06 |
| 60 | 7 | 128 | 6,341,777,088 | 7,283,244,672 | 906×906×7690 | 4 | 176.64 | 1.86244e+07 |
| 60 | 8 | 256 | 50,026,882,752 | 57,310,127,424 | 1802×1802×15370 | 4 | 353.28 | 7.44977e+07 |
| 90 | 1 | 2 | 196,608 | 3,841,608 | 30×30×190 | 4 | 4.14 | 10230.7 |
| 90 | 2 | 4 | 1,005,888 | 4,847,496 | 50×50×370 | 4 | 8.28 | 40922.8 |
| 90 | 3 | 8 | 6,746,112 | 11,593,608 | 94×94×730 | 4 | 16.56 | 163691 |
| 90 | 4 | 16 | 47,044,800 | 58,638,408 | 178×178×1450 | 4 | 33.12 | 654765 |
| 90 | 5 | 32 | 350,232,768 | 408,871,176 | 346×346×2890 | 4 | 66.24 | 2.61906e+06 |
| 90 | 6 | 64 | 2,700,464,832 | 3,109,336,008 | 682×682×5770 | 4 | 132.48 | 1.04762e+07 |
| 90 | 7 | 128 | 21,204,303,552 | 24,313,639,560 | 1354×1354×11530 | 4 | 264.96 | 4.1905e+07 |
| 90 | 8 | 256 | 168,049,080,000 | 192,362,719,560 | 2698×2698×23050 | 4 | 529.92 | 1.6762e+08 |
| 120 | 1 | 2 | 403,200 | 9,043,200 | 38×38×250 | 4 | 5.52 | 18187.9 |
| 120 | 2 | 4 | 2,275,008 | 11,318,208 | 66×66×490 | 4 | 11.04 | 72751.7 |
| 120 | 3 | 8 | 14,945,472 | 26,263,680 | 122×122×970 | 4 | 22.08 | 291007 |
| 120 | 4 | 16 | 107,604,672 | 133,868,352 | 234×234×1930 | 4 | 44.16 | 1.16403e+06 |
| 120 | 5 | 32 | 815,083,200 | 948,951,552 | 458×458×3850 | 4 | 88.32 | 4.65611e+06 |
| 120 | 6 | 64 | 6,341,777,088 | 7,290,728,640 | 906×906×7690 | 4 | 176.64 | 1.86244e+07 |
| 120 | 7 | 128 | 50,026,882,752 | 57,317,611,392 | 1802×1802×15370 | 4 | 353.28 | 7.44978e+07 |
| 120 | 8 | 256 | 397,402,130,112 | 454,719,741,504 | 3594×3594×30730 | 4 | 706.56 | 2.97991e+08 |

The maximum refinement depth below 1e7 cells is L=60: 3, L=90: 2, L=120: 1. At L=120, eight total levels need 57,317,611,392 cells; the ambiguity-check refinement depth 8 needs 454,719,741,504 cells. At L=60, refinement depth 4 already needs 18,779,712 cells. A one-finest-cell shell at L=120 eight total levels contains 7.44978e+07 cells before curvature corrections. Explicitly, the CAD wetted area at L=120 is 18187.9 lu²; at ratio 128 this gives 18187.9 × 128² = 7.44978e+07 cells for only one cell of thickness. The L=120 root alone already contains 8,640,000 cells.

### Budget-oriented L=60 ladder

| depth | level cells | cumulative cells | finest L (cells) | shell thickness/L | delta/dx | estimated peak (GiB, 943 B/cell) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 245,760 | 1,325,760 | 120 | 0.066667 | 2.76 | 1.1643 |
| 2 | 626,688 | 1,952,448 | 240 | 0.033333 | 5.52 | 1.7147 |
| 3 | 2,643,840 | 4,596,288 | 480 | 0.0125 | 11.04 | 4.0366 |

## 4. GPU feasibility and C_T versus depth

| run | refinement depth | total levels | cells | C_T | relative error | within 5% | stationary | half-window diff | trend | CI95 | wall s | s/step | peak GiB |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|

No valid C_T(depth) point was produced. The GPU attempts are startup/mechanism diagnostics only: natural-KBC and cumulant variants, wall-stress and sponge isolation, production hull placement, and an L=20/30/40/50/60 fixed-viscosity bracket all failed with non-finite populations before a stationary force window could be formed. These failures are not C_T measurements and are excluded from the accuracy verdict.

C_T uses the experimental wetted area for the frozen comparison. The CAD-area value is retained in `H1_results.json` as `C_T_cad_area` for traceability.

## 5. Cost curve

| run | depth | cells | wall s | s/step | measured peak GiB | estimated peak GiB |
|---|---:|---:|---:|---:|---:|---:|

No physical cost curve is reported because no valid force run completed. Job-level queue and wall times are retained in the machine-time account below.

## 6. Verdict and mechanism

- Cell claim falsified under repository rules: **yes**.
- Deepest tested point: **None**.
- Deepest point passes stationary + 5% + monotonic gates: **no**.
- Monotonic error decrease: **—**.
- Status: **not_run_gpu_ladder_blocked_by_startup_failure**.

The cell result is structural rather than statistical: with 2:1 refinement, a block that continues to cover the hull grows by approximately eight times in volume per added level. An eight-level ~1e7-cell claim is therefore incompatible with the repository's rectangular nested-block rule at L=120 unless the finest levels cover only a small local patch or use a different refinement factor. The GPU ladder tests whether the deepest sub-1e7 point can also meet the resistance gate; a non-stationary point is not promoted by reference proximity.

## 7. Reproduction

The following commands reproduce the intended ladder. On the audited snapshot they stop at the documented startup failure before producing a valid C_T point.

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/h1_claim.py plan \
  --output docs/suboff_accuracy/H1_cell_budget.json
PYTHONPATH=src python3 tools/suboff_accuracy/h1_claim.py run \
  --run-id sah1_l60_d2 --depth 2 --hull-length 60 --device cuda:0 \
  --steps 10000 --warmup-steps 4000 --statistics-window-steps 6000 \
  --ramp-steps 3000 --full-output /tmp/sah1_l60_d2_full.json \
  --summary-output /tmp/sah1_l60_d2_summary.json \
  --checkpoint /tmp/sah1_l60_d2_checkpoint.pt
PYTHONPATH=src python3 tools/suboff_accuracy/h1_claim.py run \
  --run-id sah1_l60_d3 --depth 3 --hull-length 60 --device cuda:0 \
  --steps 10000 --warmup-steps 4000 --statistics-window-steps 6000 \
  --ramp-steps 3000 --full-output /tmp/sah1_l60_d3_full.json \
  --summary-output /tmp/sah1_l60_d3_summary.json \
  --checkpoint /tmp/sah1_l60_d3_checkpoint.pt
```

## 8. Machine-time account

| run | job | cores | waited s | wall s | rc |
|---|---|---:|---:|---:|---:|
| sah1_l60_d2_lock_retry_1 | cj16860 | 8 | — | — | 75 |
| sah1_l60_d2_lock_retry_2 | cj16868 | 8 | — | — | 75 |
| sah1_l60_d2_bundle_fix | cj16873 | 8 | — | — | 128 |
| sah1_l60_d2_main_attempt | cj16877 | 8 | — | — | 1 |
| sah1_stability_probes_v3 | cj16884 | 8 | 218 | 61 | 0 |
| sah1_stability_probes_v4 | cj16890 | 8 | 268 | 34 | 0 |
| sah1_stability_probes_v5 | cj16893 | 8 | 319 | 59 | 0 |
| sah1_stability_probes_v6 | cj16898 | 8 | 152 | 33 | 0 |
| sah1_scale_bracket_v7 | cj16900 | 8 | 198 | 75 | 0 |
| sah1_probe_single_level_L60 | cj16902 | 8 | 622 | 4 | 1 |

## 9. Limitations and review status

- The existing frontend supports three and four total levels (refinement depths 2 and 3); two total levels are planner-only.
- Six and eight total levels were not run because even the minimum-margin L=60 five-total-level plan exceeds 1e7 cells.
- The L=60 margins are budget-oriented adaptations, not a pre-existing scripted convergence sequence.
- The L=60 ladder is a feasibility and convergence probe, not a replacement for an L=120 confirmation run.
- Only total resistance is judged; pressure/friction decomposition is not used.
- No valid C_T(depth) point was produced because nested frontend probes failed with non-finite populations during startup.
- The final single-level control stopped before step 1 because its default auxiliary CV margin reached the AMR ghost/interface layer; mechanism localization remains incomplete.
- The GPU budget was exhausted after ten submitted GPU jobs; no additional run was attempted.
- Independent adversarial review: **pending**.
- Checks performed: exact planner counts; deep-extent versus exact-mask checks through three refinement levels; two-step CPU wiring smoke; controlled GPU startup/wall/sponge/placement/scale diagnostics; frozen gate implementation.
- Checks not run: independent review; L=120 confirmation; six- and eight-total-level CFD; pressure/friction decomposition as an acceptance quantity.
- Disposition: **submit for independent review**; the executor does not self-approve.

### 完成度

| 项目 | 完成度 | 证据 |
|---|---|---|
| 格数账 | 已实测 | `H1_cell_budget.json` |
| GPU 链路 | 阻塞 | `H1_results.json` |
| 深度阶梯 | 未做（GPU 启动失败） | `H1_results.json` |
| 成本曲线 | 未做（无有效物理运行） | `H1_results.json` |
| 独立复核 | 未做 | pending |
| L=120 确认算 | 未做 | cell-budget falsification |
