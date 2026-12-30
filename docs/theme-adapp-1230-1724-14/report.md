# SUBOFF differentiable AD window peak-memory precheck audit

## 1. Case introduction

The physical backdrop is the bare-hull SUBOFF drag objective used for geometry optimization. The audit does not make a resistance-accuracy claim. It tests whether the AD-window memory precheck admits windows whose complete forward/backward peak exceeds the declared budget.

| axis | values |
|---|---|
| hull length L | 4, 8 |
| dtype | FP32, FP64 |
| solver route | eager split, GEMM split, GEMM packed |
| window W | 4, 8, 16 |
| checkpoint | off, on |
| real AD windows | 72 |

## 2. Method

Each case starts from the same rest field and differentiates the window-mean drag with respect to the complete fluid-weight tensor. The real eager or GEMM differentiable step is used; no mock kernel or synthetic allocator is involved. PyTorch CPU memory events are integrated over the complete forward and backward pass. Checkpointed and plain windows are paired.

The legacy estimate is `4 * population_fields + saved_tensor_bytes`. The corrected drop-in precheck keeps that bound for plain graphs. For checkpointed graphs it uses a fixed replay/backward workspace of 16 population fields for eager or 12 for GEMM, plus 80 B/cell/step in FP32, scaled exactly by element size. The constants are upper bounds from this measured matrix.

Raw rows, case specification, source/model/benchmark hashes, and the exact 72-case reproduction receipt are stored in JSON. The legacy example is left unchanged because its earlier saved-byte evidence is hash-bound; the new module is a drop-in `fit_window` replacement.

## 3. Calculation results

- New peak model coverage: **72/72**.
- Legacy checkpoint model coverage: **0/36**.
- Legacy checkpoint underestimation: **32.13%–137.00%** relative to the measured peak.
- Minimum new-model headroom: **1.89%**.
- Checkpoint/plain objective bitwise matches: **36/36**.
- Checkpoint/plain complete-gradient SHA-256 matches: **36/36**.
- Maximum absolute trace-closure residual: **3159 B** (tolerance 4096 B).

| dtype | solver | form | checkpoint | cases | measured peak B/cell min–max | max measured/new | legacy covers |
|---|---|---|---:|---:|---:|---:|---:|
| float32 | eager | split | 0 | 6 | 2948.2–10874.8 | 0.8737 | 6/6 |
| float32 | eager | split | 1 | 6 | 1425.9–2392.9 | 0.9587 | 0/6 |
| float32 | gemm | packed | 0 | 6 | 1584.3–4947.4 | 0.8324 | 6/6 |
| float32 | gemm | packed | 1 | 6 | 1092.0–2116.6 | 0.9656 | 0/6 |
| float32 | gemm | split | 0 | 6 | 1584.1–4947.4 | 0.8334 | 6/6 |
| float32 | gemm | split | 1 | 6 | 1092.0–2116.6 | 0.9656 | 0/6 |
| float64 | eager | split | 0 | 6 | 5896.2–21745.3 | 0.8735 | 6/6 |
| float64 | eager | split | 1 | 6 | 2849.9–4729.2 | 0.9474 | 0/6 |
| float64 | gemm | packed | 0 | 6 | 3168.2–9950.3 | 0.8470 | 6/6 |
| float64 | gemm | packed | 1 | 6 | 2291.1–4282.1 | 0.9814 | 0/6 |
| float64 | gemm | split | 0 | 6 | 3168.2–9950.3 | 0.8475 | 6/6 |
| float64 | gemm | split | 1 | 6 | 2291.1–4282.1 | 0.9814 | 0/6 |

## 4. Figures

The repository evidence format is JSON/Markdown only, so no field image is committed. The progress report embeds a generated comparison figure with measured peak versus legacy and corrected bounds. A flow-field cloud is not relevant to this allocator-accounting audit and would not test the precheck claim.

## 5. Notes and limitations

- The reference is a PyTorch CPU allocator peak, not process RSS or accelerator memory. It qualifies implementation memory budgeting only.
- The profiler trace must close within 4096 B. A fresh single-process microcase may differ from the archived sequence by at most 0.2% or 4096 B; the full 72-case sequence reproduces exactly.
- The corrected module is not wired into the legacy example, preserving immutable historical evidence. Adoption is a one-line import/function replacement.
- Constants must be re-profiled after kernel, autograd, or checkpoint implementation changes.
- No experimental resistance reference is used; no physical error percentage or engineering acceptance is claimed.

## 6. Error judgment

| quantity | reference | result | <3%? |
|---|---|---|---|
| legacy checkpoint peak bound | measured allocator peak | underestimates by 32.13%–137.00% | no |
| corrected peak bound | measured allocator peak | covers 72/72, minimum headroom 1.89% | not a percent-error claim |
| checkpoint objective | plain AD | bitwise 36/36 | yes, 0% |
| checkpoint complete gradient | plain AD | bitwise 36/36 | yes, 0% |
| SUBOFF resistance | experiment | not measured | not applicable |

Disposition: implementation evidence is consistent; engineering acceptance remains pending independent review.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-adapp-1230-1724-14_peak_window.py --output-dir docs/theme-adapp-1230-1724-14
PYTHONPATH=src python3 benchmarks/theme-adapp-1230-1724-14_peak_window.py --output-dir docs/theme-adapp-1230-1724-14 --check
PYTHONPATH=src pytest -q tests/test_theme-adapp-1230-1724-14_peak_window.py
```
