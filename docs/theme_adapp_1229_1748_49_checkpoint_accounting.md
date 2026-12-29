# Checkpoint disk lifecycle and exact accounting

## Problem

`checkpointed_gradient` previously removed every entry in a caller-supplied checkpoint directory and had no exception-safe cleanup. The disk-capacity audit also lacked exact serialized write/read bytes.

## Change

- Checkpoint files are created with invocation-private names.
- Cleanup removes only files created by the current call and runs in `finally`.
- `cleanup=False` retains files for independent filesystem verification.
- `GradResult.extra` records checkpoint file names, payload bytes, serialized write/read bytes, peak bytes, total I/O bytes, and I/O timings.
- `checkpoint_disk_plan` provides the exact tensor-payload lower bound before a run.

## Evidence

FP64 D3Q19 periodic rollout: grid=6, steps=40, tau=0.8, amplitude=0.03.

| K | checkpoints | relative gradient error | write bytes | read bytes | payload bytes |
|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 0.000e+00 | 1379720 | 1379720 | 1313280 |
| 2 | 20 | 0.000e+00 | 689860 | 689860 | 656640 |
| 4 | 10 | 0.000e+00 | 344930 | 344930 | 328320 |
| 8 | 5 | 0.000e+00 | 172465 | 172465 | 164160 |
| 16 | 3 | 0.000e+00 | 103479 | 103479 | 98496 |
| 40 | 1 | 0.000e+00 | 34493 | 34493 | 32832 |

Maximum gradient relative error: **0.000e+00** against full BPTT (gate `<=1e-12`).

Normal cleanup: **4/4** foreign files preserved, **0** created residuals.

Exception cleanup: **4/4** foreign files preserved, **0** created residuals.

## Verification

```bash
PYTHONPATH=src python3 -m pytest tests/test_theme_adapp_1229_1748_49_checkpoint_accounting.py tests/test_diff3d_checkpoint_gradient.py tests/test_diff3d_envelope.py tests/test_solver3d.py -q
PYTHONPATH=src python3 benchmarks/theme_adapp_1229_1748_49_checkpoint_accounting.py --output-dir docs/evidence/theme_adapp_1229_1748_49
PYTHONPATH=src python3 benchmarks/theme_adapp_1229_1748_49_checkpoint_accounting.py --output-dir docs/evidence/theme_adapp_1229_1748_49 --check
```

## Limitations

The evidence is small-grid and filesystem-local. Serialized byte counts include the current container format overhead; production capacity and throughput are not claimed. No figure is included because the complete evidence is scalar accounting and lifecycle state, for which a field plot would add no information.

Raw data: `docs/evidence/theme_adapp_1229_1748_49/results.json`.
