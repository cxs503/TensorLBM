# SUBOFF differentiable GEMM saved-byte model audit

## 1. Case introduction

The physical backdrop is the bare-hull SUBOFF drag objective used for geometry optimization. This audit does not compute a resistance accuracy claim; it tests the memory precheck that chooses a differentiable AD window. The matrix uses L=4/8, W=4/8/16, FP32/FP64, eager/GEMM split/GEMM packed, and checkpoint on/off (72 real AD windows).

## 2. Method

Each window starts from the same rest field and differentiates the window-mean drag with respect to the complete fluid-weight tensor. Autograd saved-tensor hooks count bytes during the forward window. The subject model is `saved_per_cell`; FP64 scales the FP32 model by two. Checkpointed and plain windows are paired, and both the objective bits and SHA-256 of the complete gradient must match. Raw rows, source commit, and subject/benchmark hashes are stored in `results.json`. Check mode reruns all 72 windows and requires raw measurements to match the archive exactly.

## 3. Calculation results

| dtype | solver | form | checkpoint | measured min–max B/cell/step | model B/cell/step | covered |
|---|---|---|---:|---:|---:|---:|
| float32 | eager | split | 0 | 764.149294–765.348307 | 768.0 | 6/6 |
| float32 | eager | split | 1 | 76.000000–76.000000 | 76.0 | 6/6 |
| float32 | gemm | packed | 0 | 392.369377–396.164062 | 400.0 | 6/6 |
| float32 | gemm | packed | 1 | 76.000000–76.000000 | 76.0 | 6/6 |
| float32 | gemm | split | 0 | 392.265571–395.226562 | 400.0 | 6/6 |
| float32 | gemm | split | 1 | 76.000000–76.000000 | 76.0 | 6/6 |
| float64 | eager | split | 0 | 1528.171208–1529.546224 | 1536.0 | 6/6 |
| float64 | eager | split | 1 | 152.000000–152.000000 | 152.0 | 6/6 |
| float64 | gemm | packed | 0 | 788.405421–795.661458 | 800.0 | 6/6 |
| float64 | gemm | packed | 1 | 152.000000–152.000000 | 152.0 | 6/6 |
| float64 | gemm | split | 0 | 788.197809–793.786458 | 800.0 | 6/6 |
| float64 | gemm | split | 1 | 152.000000–152.000000 | 152.0 | 6/6 |

New-model coverage: **72/72**. Old GEMM FP32 model underestimates **12/12** cases; its shortfall relative to the measurement is **33.973%–34.623%**. Equivalently, the measurement is at least **51.454%** above the old model.

Checkpoint/plain objective bitwise matches: **36/36**; complete-gradient bitwise matches: **36/36**.

## 4. Figures

No field figure is included. This is a scalar allocator-accounting audit; the grouped table and raw per-case JSON fully represent the evidence, and a flow-field cloud plot would not test the saved-byte claim.

## 5. Notes and limitations

The measurement is small-grid CPU allocator accounting, not resident memory or accelerator memory. The constants are conservative for the current implementation and must be re-profiled after kernel or autograd changes. The audit does not establish SUBOFF resistance accuracy or engineering acceptance, and it does not replace professional review or approval.

## 6. Error judgment

| quantity | reference | result | <3%? |
|---|---|---|---|
| saved-byte model | autograd hooks | upper bound 72/72 | not a percent-error claim |
| checkpoint objective | plain AD | bitwise 36/36 | yes, 0% |
| checkpoint gradient | plain AD | bitwise 36/36 | yes, 0% |

There is no experimental resistance reference in this task, so no physical error percentage is claimed. The result supports only the implementation memory-budget correction and remains pending independent verification.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-adapp-1230-0932-93_saved_bytes.py --output-dir docs/theme-adapp-1230-0932-93
PYTHONPATH=src python3 benchmarks/theme-adapp-1230-0932-93_saved_bytes.py --output-dir docs/theme-adapp-1230-0932-93 --check
```
