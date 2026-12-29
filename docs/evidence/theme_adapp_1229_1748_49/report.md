# Differentiable LBM checkpoint disk lifecycle and accounting

## Scope

FP64 D3Q19 periodic rollout, grid=6, steps=40; six checkpoint intervals are compared with full BPTT.

## Method

Each case retains its invocation-private checkpoint files, independently stats them, and compares the recorded write/read bytes with the filesystem. Two lifecycle probes pre-place four foreign files: one completes normally and one raises from the loss after checkpoints have been written.

## Results

| K | checkpoints | rel grad | stat write B | recorded write B | read B | payload B |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 0.000e+00 | 1379720 | 1379720 | 1379720 | 1313280 |
| 2 | 20 | 0.000e+00 | 689860 | 689860 | 689860 | 656640 |
| 4 | 10 | 0.000e+00 | 344930 | 344930 | 344930 | 328320 |
| 8 | 5 | 0.000e+00 | 172465 | 172465 | 172465 | 164160 |
| 16 | 3 | 0.000e+00 | 103479 | 103479 | 103479 | 98496 |
| 40 | 1 | 0.000e+00 | 34493 | 34493 | 34493 | 32832 |

Maximum gradient relative error: **0.000e+00** (gate `<=1e-12`).

Normal cleanup preserved **4/4** foreign files and left **0** created residuals.

Exception cleanup preserved **4/4** foreign files and left **0** created residuals.

## Limitations

The audit uses a small grid and measures serialized file size on the current filesystem. It does not claim production-scale throughput or capacity.

No figure is included because this backend audit is fully represented by the scalar accounting table and raw JSON; a field plot would not add evidence.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme_adapp_1229_1748_49_checkpoint_accounting.py --output-dir docs/evidence/theme_adapp_1229_1748_49
PYTHONPATH=src python3 benchmarks/theme_adapp_1229_1748_49_checkpoint_accounting.py --output-dir docs/evidence/theme_adapp_1229_1748_49 --check
```
