# L=120 sharded-AD cheapest-path recompute with the corrected SUBOFF saved-bytes model

**Task key:** `theme-adapp-1229-2337-19`
**Verdict:** **PASS** — the corrected SUBOFF saved-bytes model falsifies the 20-step confirmation
window at every 6/8/12 GiB/rank cap; the 6 GiB cheapest path flips from the split W1 path to the
packed W4 path.

## 1. Case introduction

The T02 scale ledger (`theme_adapp_1229_1759_53`) recommended the cheapest path for the L=120
sharded-AD confirmation run using the periodic-box saved-bytes model
(`saved_bytes ~= steps * (2136 + 163.4 * cells)`).  The independent saved-bytes audit
(`theme-adapp-1229-2143-29`) falsified that model for the real SUBOFF drag graph: the actual graph
saves **6.153-10.555x** more bytes per cell per step than the periodic estimate, and the audit
fitted a corrected per-step model

`saved_per_step = -311785.789293 + 825.255949 * cells_per_rank` bytes (R^2 = 0.999060).

The audit recomputed the corrected RSS at W=20/200/2000 but did **not** recompute the
max-feasible window or the cheapest-path recommendation.  This tool completes that step.

| item | value |
|---|---|
| archived L=120 records / groups | 20 / 15 |
| grid | 252 x 252 x 720 (45,722,880 cells) |
| window grid | 1, 2, 4, 8, 16, 20, 40, 80, 160, 200, 400, 800, 1600, 2000 |
| memory caps (GiB/rank) | 6, 8, 12 |
| confirmation window | 20 steps |
| corrected model source | `docs/theme-adapp-1229-2143-29/theme-adapp-1229-2143-29_results.json` |
| backward-time ratio | 1.1631865477872099 (T02 calibration median) |

## 2. Method

1. Extract the 20 archived L=120 records from the six JSON sources (zero manual transcription)
   and group them into 15 groups with per-group medians (identical to the T02 ledger).
2. Load the corrected SUBOFF per-step saved-bytes model from the audit results.
3. For each group, compute the corrected per-rank RSS on the fine window grid:
   `corrected_rss(W) = measured_rss + (fixed + slope * cells_per_rank) * (W - W_measured) / GiB`.
4. For each cap, find the max feasible window W_max (largest grid window with corrected RSS <= cap).
5. Select the cheapest path: the group with the minimum AD seconds per step (faster of exact and
   split-BF16 estimate) among groups with a feasible window; report whether a 20-step window is
   feasible.
6. Cross-validate the corrected RSS against the audit's `corrected_extrapolation` at W=20/200/2000
   (45 points, relative difference <= 1e-9).
7. Compare with the original T02 recommendation.

## 3. Results

### 3.1 Corrected recommendation

| cap (GiB/rank) | cheapest path | form | AD s/step | W_max | RSS at W_max (GiB) | 20-step feasible |
|---:|---|---|---:|---:|---:|:---:|
| 6 | packed\|W4\|r16\|t24\|sdffloat32 | exact | 1.39267851 | 2 | 2.814 | no |
| 8 | packed\|W4\|r16\|t24\|sdffloat32 | exact | 1.39267851 | 4 | 7.206 | no |
| 12 | packed\|W4\|r16\|t24\|sdffloat32 | exact | 1.39267851 | 4 | 7.206 | no |

### 3.2 Comparison with the original T02 recommendation

| cap (GiB/rank) | original path | original AD s/step | corrected path | corrected AD s/step | W_max | path changed |
|---:|---|---:|---|---:|---:|:---:|
| 6 | split\|W1\|r16\|t24\|sdffloat32 | 3.27388413 | packed\|W4\|r16\|t24\|sdffloat32 | 1.39267851 | 2 | yes |
| 8 | packed\|W4\|r16\|t24\|sdffloat32 | 1.39267851 | packed\|W4\|r16\|t24\|sdffloat32 | 1.39267851 | 4 | no |
| 12 | packed\|W4\|r16\|t24\|sdffloat32 | 1.39267851 | packed\|W4\|r16\|t24\|sdffloat32 | 1.39267851 | 4 | no |

### 3.3 Key finding

The corrected model shows that **no L=120 group can run a 20-step confirmation window under any of
the 6/8/12 GiB/rank caps**.  At W=20 the best group (packed|W4|r16|t24|sdffloat32) needs
**42.343 GiB/rank** (the periodic model had estimated 14.164 GiB/rank, a 3.0x underestimate).  The
confirmation run therefore needs either a larger memory cap, checkpointing, or a shorter AD window
(W <= 4 at 8/12 GiB, W <= 2 at 6 GiB).

### 3.4 Cross-validation

45/45 corrected-RSS points at W=20/200/2000 match the independent audit to a maximum relative
difference of **0.0e+00** (tolerance 1e-9).

## 4. Error judgment

The corrected RSS at the measured window equals the measured RSS exactly (model consistency,
relative difference 0.0).  The cross-validation against the independent audit is bitwise-close
(max relative difference 0.0e+00, well below the 1e-9 tolerance and far below 3%).  The corrected
model is a linear extrapolation from L=12/16/20 SUBOFF measurements (45,000-211,680 cells) to the
L=120 per-rank cell count (2,857,680 cells for r16); the extrapolation range is labelled, and no
physical error percentage is claimed for it.

## 5. Limits

* The corrected model is a per-step linear fit; it does not model allocator growth, fragmentation,
  or checkpointing.
* The split-BF16 path's RSS is estimated with the exact-path model (conservative: BF16 saved
  tensors are smaller, so the true split-BF16 W_max may be larger).
* The AD seconds per step are assumed window-independent (linear window scaling), as in the T02
  ledger.
* The 20-step feasibility verdict is for the exact (FP64) SUBOFF drag graph; a different objective
  or boundary condition would change the saved-bytes profile.

## 6. Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1229-2337-19_l120_path_recompute.py \
  --output docs/theme-adapp-1229-2337-19/theme-adapp-1229-2337-19_results.json
PYTHONPATH=src python3 tools/theme-adapp-1229-2337-19_l120_path_recompute.py \
  --check --results docs/theme-adapp-1229-2337-19/theme-adapp-1229-2337-19_results.json
PYTHONPATH=src pytest -q tests/test_theme-adapp-1229-2337-19_l120_path_recompute.py
```

Independent review is pending.
