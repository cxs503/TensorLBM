# MCMP verification benchmark replay

The [maintained runner](../../../benchmarks/mcmp_verify_bench.py) completed the
full CPU protocol on [`51385be4`](https://github.com/cxs503/TensorLBM/commit/51385be4b55df8d8db52204a683a35c7b44d7b10).
It used the 96-cell Laplace grid and 12,000 steps per coexistence, Laplace and
spurious-current run.

| Cross-coupling | Fitted surface tension | Maximum relative fit residual |
| --- | ---: | ---: |
| -2.50 | 0.189379 | 1.664% |
| -2.75 | 0.205705 | 1.079% |
| -3.00 | 0.212824 | 1.309% |

All nine spurious-current runs reported convergence. The two existing checks
for full-protocol acceptance and the 2-D Laplace factor ran against this replay
and passed. Their assertions and tolerances were unchanged.

[Raw results](replays/2026-12-16-51385be4/results.json) · [field snapshot](replays/2026-12-16-51385be4/hero_fields.npz) ·
[stdout](replays/2026-12-16-51385be4/stdout.log) · [revision, command and checksums](replays/2026-12-16-51385be4/receipt.json)

The [published report](../../../docs/MCMP_VERIFY_BENCH.md) describes an earlier
run. Its original result JSON and OSS consumption-chain file are still missing
from the inspected Git trees. This receipt records a separate computation and
does not supply the historical report's missing inputs.
