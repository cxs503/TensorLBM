# Non-cubic D3Q19 checkpoint resource accounting

## 1. Case introduction

The case is the differentiable periodic D3Q19 BGK step with `tau=0.8`. Six FP64 non-cubic population shapes use 6 or 8 steps and checkpoint segments of 2 or 3. The `(19,4,4,2)`, 6-step, segment-2 row is the predeclared regression anchor.

## 2. Method

Each row runs in a fresh process. PyTorch CPU `[memory]` events are integrated by timestamp to obtain peak incremental allocated bytes; the trace must close at zero. The legacy cubic assumption and the corrected shape-aware payload/model are recorded side by side. Full BPTT is the arithmetic reference for the objective and tau gradient.

## 3. Calculation results

| shape | steps | segment | payload exact | legacy payload factor | peak bytes | model covers | legacy model factor | grad rel |
|---|---:|---:|---|---:|---:|---|---:|---:|
| 19x4x4x2 | 6 | 2 | True | 4.000 | 89856 | True | 2.345 | 0.000e+00 |
| 19x4x4x2 | 8 | 3 | True | 4.000 | 94720 | True | 2.472 | 0.000e+00 |
| 19x2x3x4 | 6 | 2 | True | 0.375 | 67520 | True | 0.226 | 0.000e+00 |
| 19x2x3x4 | 8 | 3 | True | 0.375 | 71168 | True | 0.238 | 0.000e+00 |
| 19x3x2x5 | 6 | 2 | True | 0.240 | 84272 | True | 0.145 | 0.000e+00 |
| 19x3x2x5 | 8 | 3 | True | 0.240 | 88832 | True | 0.152 | 0.000e+00 |

Exact payloads: **6/6**; corrected model coverage: **6/6**; closed traces: **6/6**.

Maximum gradient relative error: **0.000e+00** (gate `<=1e-12`). Maximum objective relative error: **0.000e+00**.

The archived baseline implementation recorded **3648** payload bytes versus **14592** actual tensor bytes (**4.000x** underestimate), and a **38320**-byte model versus a **99584**-byte measured peak (**2.599x** underestimate).

## 4. Figures

No field figure is included: this backend resource-accounting case is fully represented by the scalar payload/peak table and raw JSON. A field cloud map would not test the shape-dependent byte count.

## 5. Notes and limitations

The profiler measures incremental allocator events on the CPU runner, not resident memory or accelerator memory. The corrected model remains the same conservative implementation-specific envelope, now evaluated with the actual extents. Serialized file size includes container overhead and is intentionally not equated with tensor payload bytes.

## 6. Error judgment

| quantity | reference | maximum error | <3%? |
|---|---|---:|---|
| terminal objective | full BPTT | 0.000e+00 | yes |
| tau gradient | full BPTT | 0.000e+00 | yes |
| checkpoint payload | exact tensor numel x element size | 0 bytes | yes |
| reverse-memory model | profiler allocation peak | upper bound, 6/6 covered | not a percent-error claim |

The numerical references are exact arithmetic controls. The memory criterion is conservative upper-bound coverage, not a 3% error band.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme_adapp_1230_1315_88_non_cubic_checkpoint_accounting.py --output-dir docs/theme_adapp_1230_1315_88
PYTHONPATH=src python3 benchmarks/theme_adapp_1230_1315_88_non_cubic_checkpoint_accounting.py --output-dir docs/theme_adapp_1230_1315_88 --check
```
