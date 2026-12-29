# Segment-dependent checkpoint reverse peak-memory audit

## 1. Case introduction

The physical case is a periodic D3Q19 BGK Arnold–Beltrami–Childflow rollout with `tau=0.8` and amplitude `0.03`. Grids are 4, 8, and 16; steps are 8, 16, 32, and 64; checkpoint segments are 1, 8, 16, and 32. FP32 and FP64 are measured. Every row runs in a fresh child process, and only the checkpointed call is inside the profiler window.

## 2. Method

PyTorch CPU `[memory]` events are integrated by timestamp to obtain peak incremental allocated bytes. The trace must return to zero. The old five-state model is retained as a falsification control. The corrected model counts the segment cache, one-step saved tensors, live states, and a conservative reverse workspace.

## 3. Calculation results

| grid | steps | segment | dtype | measured states | old model | new model | grad rel |
|---:|---:|---:|---|---:|---:|---:|---:|
| 4 | 16 | 1 | float32 | 18.438 | 5.000 | 30.742 | 0.000e+00 |
| 4 | 32 | 16 | float32 | 32.439 | 5.000 | 33.742 | 0.000e+00 |
| 4 | 32 | 32 | float32 | 48.439 | 5.000 | 49.742 | 0.000e+00 |
| 8 | 16 | 1 | float32 | 18.377 | 5.000 | 30.645 | 0.000e+00 |
| 8 | 32 | 16 | float32 | 32.377 | 5.000 | 33.645 | 0.000e+00 |
| 8 | 32 | 32 | float32 | 48.377 | 5.000 | 49.645 | 0.000e+00 |
| 16 | 16 | 1 | float32 | 18.370 | 5.000 | 30.633 | 0.000e+00 |
| 16 | 32 | 16 | float32 | 32.370 | 5.000 | 33.633 | 0.000e+00 |
| 16 | 32 | 32 | float32 | 48.370 | 5.000 | 49.633 | 0.000e+00 |
| 4 | 16 | 1 | float64 | 18.420 | 5.000 | 30.742 | 0.000e+00 |
| 4 | 32 | 16 | float64 | 32.421 | 5.000 | 33.742 | 0.000e+00 |
| 4 | 32 | 32 | float64 | 48.421 | 5.000 | 49.742 | 0.000e+00 |
| 8 | 16 | 1 | float64 | 18.375 | 5.000 | 30.645 | 0.000e+00 |
| 8 | 32 | 16 | float64 | 32.375 | 5.000 | 33.645 | 0.000e+00 |
| 8 | 32 | 32 | float64 | 48.375 | 5.000 | 49.645 | 0.000e+00 |
| 16 | 16 | 1 | float64 | 18.369 | 5.000 | 30.633 | 0.000e+00 |
| 16 | 32 | 16 | float64 | 32.369 | 5.000 | 33.633 | 0.000e+00 |
| 16 | 32 | 32 | float64 | 48.369 | 5.000 | 49.633 | 0.000e+00 |
| 8 | 8 | 8 | float64 | 24.375 | 5.000 | 30.645 | 0.000e+00 |
| 8 | 64 | 8 | float64 | 29.375 | 5.000 | 30.645 | 0.000e+00 |

Cases: **20**; corrected-model upper-bound coverage: **20/20**.

Old five-state model underestimates **20/20** measured peaks; the largest measured/old-model ratio is **9.688x**.

Minimum corrected-model margin over the measured peak: **1.264 population states**.

Maximum AD/full-BPTT gradient relative error: **0.000e+00** (gate `<=1e-12`).

## 4. Figures

No field figure is included: this backend audit is fully represented by the scalar memory-envelope table and raw JSON, and a field plot would add no evidence for the peak-memory claim.

## 5. Notes and limitations

The audit measures small CPU grids and allocator allocations, not resident memory or accelerator memory. The corrected constants are a conservative capacity model for this implementation; they are not a universal allocator prediction. The 30-state small-segment floor is deliberately conservative; it should be re-profiled if the one-step kernel or autograd runtime changes.

## 6. Error judgment

| quantity | reference | maximum error | <3%? |
|---|---|---:|---|
| terminal objective | full BPTT | 0.000e+00 | yes |
| tau gradient | full BPTT | 0.000e+00 | yes |
| peak-memory model | profiler allocation peak | upper bound, 20/20 covered | not a percent-error claim |

The gradient and objective references are exact arithmetic controls, so both explicit percent-error questions are answered yes. Memory has no single experimental reference value; the predeclared criterion is conservative upper-bound coverage rather than a 3% error band.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme_adapp_1229_2219_60_peak_memory.py --output-dir docs/theme_adapp_1229_2219_60
PYTHONPATH=src python3 benchmarks/theme_adapp_1229_2219_60_peak_memory.py --output-dir docs/theme_adapp_1229_2219_60 --check
```
