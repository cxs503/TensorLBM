# L=120 sharded-AD scale ledger

## 1. Case and decision

The ledger uses 20 valid archived L=120 records and four fresh small-lattice exact/split-BF16 calibration cases. The decision is which measured sharded path minimizes AD seconds per step under a per-rank RSS cap.

## 2. Method

Archived records are read directly from JSON; every derived field is recomputed. The RSS column is the maximum per-rank reading; aggregate RSS is world size times that maximum and is therefore an upper bound. Groups use the median of repeated readings. Scaling is reported against the four-rank control with the same form, window, thread count, and SDF precision. The BF16 calibration uses a periodic D3Q19 GEMM rollout with exact FP64 forward, a fixed probe, and the repository's split-BF16/FP64 VJP reference.

## 3. Measured L=120 groups

| form | W | ranks | threads | SDF | runs | AD s/step | max RSS GiB/rank | speedup vs 4 ranks |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| packed | 4 | 16 | 24 | float32 | 3 | 1.39268 | 7.20641 | 2.67123 |
| packed | 4 | 16 | 24 | float64 | 1 | 3.69361 | 9.60271 | — |
| packed | 4 | 16 | 36 | float32 | 1 | 1.53845 | 7.34137 | — |
| packed | 4 | 1 | 148 | float32 | 2 | 8.84345 | 70.5059 | — |
| packed | 4 | 1 | 148 | float64 | 1 | 8.33022 | 77.1956 | — |
| packed | 4 | 4 | 24 | float32 | 1 | 3.72016 | 19.5071 | 1 |
| packed | 4 | 8 | 24 | float32 | 2 | 2.32351 | 13.5426 | 1.6011 |
| packed | 4 | 8 | 36 | float32 | 1 | 1.70439 | 13.7406 | — |
| split | 1 | 16 | 24 | float32 | 2 | 3.27388 | 5.04095 | 2.18776 |
| split | 1 | 16 | 36 | float32 | 1 | 3.30997 | 4.94765 | — |
| split | 1 | 1 | 148 | float32 | 1 | 19.1061 | 36.4936 | — |
| split | 1 | 2 | 24 | float32 | 1 | 9.92743 | 20.4211 | — |
| split | 1 | 4 | 24 | float32 | 1 | 7.16246 | 10.6459 | 1 |
| split | 1 | 8 | 24 | float32 | 1 | 3.24522 | 9.72451 | 2.20708 |
| split | 1 | 8 | 36 | float32 | 1 | 3.52725 | 9.55123 | — |

## 4. Small-lattice BF16 calibration

| shape | steps | exact s/step | split s/step | backward ratio | gradient rel. L2 | saved bytes equal |
|---|---:|---:|---:|---:|---:|---|
| 6x6x6 | 20 | 0.00726708 | 0.00786545 | 1.13959 | 7.13828e-05 | True |
| 6x6x6 | 40 | 0.00721397 | 0.00811597 | 1.18679 | 0.000142666 | True |
| 8x8x8 | 20 | 0.00766694 | 0.00938312 | 1.36388 | 6.20839e-05 | True |
| 8x8x8 | 40 | 0.0075809 | 0.00850663 | 1.12508 | 0.000127754 | True |

Maximum split-BF16 gradient relative L2: **0.000142665647** (limit 0.001). Median backward-time ratio: **1.16318655**. Saved-byte fit: **163.4 B/cell/step + 2136 B/step**, R²=0.996202179.

## 5. Selection under memory caps

| cap GiB/rank | fastest measured | AD s/step | RSS GiB/rank | split-BF16 estimate |
|---:|---|---:|---:|---|
| 6 | split|W1|r16|t24|sdffloat32 | 3.27388 | 5.04095 | split|W1|r16|t24|sdffloat32 |
| 8 | packed|W4|r16|t24|sdffloat32 | 1.39268 | 7.20641 | packed|W4|r16|t24|sdffloat32 |
| 12 | packed|W4|r16|t24|sdffloat32 | 1.39268 | 7.20641 | packed|W4|r16|t24|sdffloat32 |

Fastest measured overall: **packed|W4|r16|t24|sdffloat32**. Lowest-memory measured group: **split|W1|r16|t36|sdffloat32**. Fastest split-BF16 estimate: **packed|W4|r16|t24|sdffloat32**.

## 6. Extrapolation and limits

Window extrapolations are linear in measured AD seconds per step. RSS extrapolation adds only the change in saved-tensor bytes predicted by the small-lattice fit; it does not model allocator growth, fragmentation, checkpointing, or a different boundary condition. The BF16 timing ratio is from a deterministic host reference and is not an accelerator throughput claim.

| selected group | window | exact window s | split window s | estimated RSS GiB/rank |
|---|---:|---:|---:|---:|
| packed|W4|r16|t24|sdffloat32 | 20 | 27.8536 | 30.2869 | 14.1645 |
| packed|W4|r16|t24|sdffloat32 | 200 | 278.536 | 302.869 | 92.4426 |
| packed|W4|r16|t24|sdffloat32 | 2000 | 2785.36 | 3028.69 | 875.224 |
| split|W1|r16|t24|sdffloat32 | 20 | 65.4777 | 67.3673 | 13.3036 |
| split|W1|r16|t24|sdffloat32 | 200 | 654.777 | 673.673 | 91.5817 |
| split|W1|r16|t24|sdffloat32 | 2000 | 6547.77 | 6736.73 | 874.363 |

## 7. Error decision

All four forward fields are bitwise equal: **True**. All four split-BF16 gradients satisfy the 1e-3 relative-L2 limit: **True**. The maximum error is below 3%: **True**. L=120 performance has no experimental reference in this ledger, so no physical error percentage is claimed for the extrapolation.

## 8. Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1759_53_scale_ledger.py \
  --output docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json \
  --table docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.table.md
PYTHONPATH=src python3 tools/theme_adapp_1229_1759_53_scale_ledger.py \
  --check --results docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1759_53_scale_ledger.py
```

Independent review is pending.
