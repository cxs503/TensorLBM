# L=120 sharded-AD scale ledger (theme_adapp_1229_1759_53)

## Task and acceptance

Build a reproducible scale-selection ledger for split-BF16 FP64 VJP on the L=120 sharded AD path. The tool extracts archived L=120 readings without manual transcription, runs four small-lattice exact/split-BF16 calibration cases, and reports per-rank RSS, AD seconds per step, scaling, saved bytes, and the fastest path under explicit memory caps.

Acceptance evidence: 20 archived records, 15 grouped configurations, four calibration cases, eight ledger checks passed, and an independent `--check` verifier.

## Data and method

- Archived inputs: `docs/evidence/ad_shard1/runs_p1p.json` through `runs_p1u.json`.
- Numerical reference: `tools/theme_adapp_1229_1559_63_bf16_vjp.py`.
- Calibration: periodic D3Q19 GEMM rollouts on 6x6x6 and 8x8x8 lattices for 20 and 40 steps, three timed repeats, one thread, FP64 state and accumulation.
- Derived metrics: cells per rank, AD seconds per step, aggregate cell throughput, maximum per-rank RSS, aggregate RSS upper bound, and speedup against the matching four-rank control.
- Memory extrapolation: measured L=120 RSS plus the change in saved-tensor bytes predicted by `163.4 B/cell/step + 2136 B/step` (R²=0.996202179).

## Key results

- Maximum split-BF16 gradient relative L2: **0.000142665647**, below the 1e-3 limit and below 3%.
- Median backward-time ratio: **1.16318655**.
- Fastest measured path: **packed|W4|r16|t24|sdffloat32**.
- Lowest-memory measured path: **split|W1|r16|t36|sdffloat32**.
- Under a 6 GiB/rank cap: **split|W1|r16|t24|sdffloat32** at 3.27388413 AD s/step and 5.04095078 GiB/rank.
- Under an 8 GiB/rank cap: **packed|W4|r16|t24|sdffloat32** at 1.39267851 AD s/step and 7.20641327 GiB/rank.
- No-checkpoint extrapolation for the fastest measured path: W=20 is 14.1645 GiB/rank, while W=2000 is 875.224 GiB/rank; a production W=2000 rollout therefore needs checkpointing or a shorter AD window.

## Limits

The BF16 timing ratio comes from the deterministic host reference, not an accelerator. Window extrapolation is linear and adjusts RSS only by saved-tensor bytes; it does not model allocator growth, fragmentation, checkpointing, or a different boundary condition. The L=120 performance extrapolation has no experimental reference, so no physical error percentage is claimed for it.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1759_53_scale_ledger.py \
  --output docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json \
  --table docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.table.md
PYTHONPATH=src python3 tools/theme_adapp_1229_1759_53_scale_ledger.py \
  --check --results docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1759_53_scale_ledger.py
```

Independent review is pending.
