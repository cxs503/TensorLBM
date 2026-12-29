# Independent SUBOFF saved-bytes transfer audit

**Task key:** `theme-adapp-1229-2143-29`  
**Verdict:** **PASS** — the periodic saved-byte calibration is internally reproducible but its transfer to the SUBOFF drag graph is falsified.

## 1. Case introduction

The archived L=120 sharded-AD scale ledger uses a periodic D3Q19 random-probe loss to calibrate saved-tensor bytes, then applies that model to real SUBOFF drag rollouts. These are different autograd graphs: the drag objective evaluates momentum-exchange force on probe fields and saves substantially more tensors per cell per step.

| item | value |
|---|---|
| archived L=120 records / groups | 20 / 15 |
| archived state dtype | float32 for all 20 records |
| periodic calibration | FP64, shapes 6³ and 8³, 20/40 steps, 4 cases |
| real SUBOFF micro geometry | bare hull, L=12/16/20, grid cells 45,000/110,976/211,680 |
| real SUBOFF windows | 2/4/8 steps |
| drag-gradient cases | L=12/16, 4 steps, 3 geometry multipliers |
| solver form | GEMM split, checkpoint off |
| acceptance limits | transfer underestimate >15%; gradient relative L2 ≤1e-3 |

## 2. Method

1. Independently re-read the six archived JSON sources and recompute all 20 records, 15 groups, medians, throughput, RSS and scaling fields without importing the original ledger tool.
2. Independently refit the four periodic saved-byte cases and rerun their deterministic numerical calibration with the repository split-BF16 reference backend.
3. Measure `torch.autograd.graph.saved_tensors_hooks` bytes on the real `suboff_drag_loss` graph for nine SUBOFF cases.
4. Fit two explicit models: a per-step model `saved_per_step = fixed + slope*cells` and a full model `saved = steps*(fixed + slope*cells) + one_time*cells + constant`.
5. Compare the archived periodic estimate with the measured SUBOFF graph in every case.
6. Differentiate the real drag objective with exact AD and split-BF16 AD, and compare exact AD with central differences at step 1e-3.
7. Rebuild the archived extrapolation with the SUBOFF per-step model and mark BF16 applicability from the actual state-dtype contract.

All runs are single-threaded CPU FP64 micro cases. Timings are not acceptance evidence.

## 3. Results

### 3.1 Archived ledger reproduction

- record count: **20**
- group count: **15**
- maximum record difference: **0.0e+00**
- maximum group difference: **0.0e+00**
- periodic model maximum difference: **0.0e+00**
- periodic numerical rerun: **4/4** saved-byte and loss values match the archive; exact/split fields are bitwise equal; gradient relative L2 matches the archive.

### 3.2 Periodic-to-SUBOFF transfer

The archived periodic model is:

`saved_bytes ≈ steps * (2136.000000 + 163.400000 * cells)`

| L | steps | cells | actual SUBOFF bytes | periodic estimate | actual/periodic | periodic underestimate |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 2 | 45000 | 149951016 | 14710272 | 10.194 | 90.19% |
| 12 | 4 | 45000 | 220656504 | 29420544 | 7.500 | 86.67% |
| 12 | 8 | 45000 | 362067480 | 58841088 | 6.153 | 83.75% |
| 16 | 2 | 110976 | 382845616 | 36271229 | 10.555 | 90.53% |
| 16 | 4 | 110976 | 570261968 | 72542458 | 7.861 | 87.28% |
| 16 | 8 | 110976 | 945094672 | 145084915 | 6.514 | 84.65% |
| 20 | 2 | 211680 | 719597056 | 69181296 | 10.402 | 90.39% |
| 20 | 4 | 211680 | 1066425104 | 138362592 | 7.707 | 87.03% |
| 20 | 8 | 211680 | 1760081200 | 276725184 | 6.360 | 84.28% |

**9/9** cases exceed the predeclared 15% underestimate limit. The actual graph saves **6.153–10.555×** the periodic estimate.

### 3.3 Corrected SUBOFF model

Per-step fit:

`fixed = -311785.789293 B/step`, `slope = 825.255949 B/cell/step`, `R² = 0.999060`, maximum relative residual = 4.16%.

Full fit: `R² = 0.999635`, maximum relative residual = 3.25%, one-time term = 1761.000000 B/cell + 528.000000 B.

Applying the per-step model to the archived groups changes the estimated RSS growth by **5.050–5.050×** (mean 5.050×). This is a corrected extrapolation, not a new L=120 measurement.

### 3.4 Real drag-objective gradients

| L | split-BF16 vs exact AD | exact AD vs central FD | loss bitwise equal |
|---:|---:|---:|---|
| 12 | 1.221e-06 | 1.425e-06 | True |
| 16 | 3.412e-06 | 4.687e-06 | True |

Both gates pass the predeclared `1e-3` relative-L2 limit.

### 3.5 FP32/BF16 contract

`SuboffAdConfig(dtype="float32", backward_precision="bfloat16")` is rejected with `ValueError: mixed backward requires FP64 GEMM forward`. Therefore the split-BF16 estimate is **not applicable** to any of the archived float32-state L=120 groups.

## 4. Figures

The committed evidence is JSON/Markdown only. The final progress report embeds a generated comparison figure with (left) measured SUBOFF versus periodic saved bytes and (right) drag-gradient errors against the 1e-3 gate. A flow-field cloud is not relevant to this graph-accounting audit and is therefore not reported as physical-field evidence.

## 5. Notes and limitations

- Saved bytes are autograd bookkeeping, not process RSS; allocator growth, fragmentation and workspaces are not modeled.
- The corrected model is fitted at L=12/16/20 and extrapolated to L=120. Direct L=120 saved-byte instrumentation was not run.
- Split-BF16 gradient correctness is demonstrated on FP64 SUBOFF only. The archived FP32 path rejects mixed backward.
- The audit uses the repository solver and BF16 reference backend; it is independent in orchestration and accounting, not a second solver implementation.
- Periodic timing ratios are not used to support any performance claim.

## 6. Checks not run

- Direct saved-byte instrumentation of an L=120 SUBOFF rollout.
- Accelerator or distributed execution.
- Process-RSS measurement and allocator/workspace modeling.
- A second independent solver implementation.

## 7. Error judgment and disposition

- Periodic saved-byte transfer versus the real SUBOFF baseline: **83.75–90.53% underestimate**, therefore **not <3%** and not acceptable for scale selection.
- Split-BF16 drag gradient versus exact AD: **1.221e-6 / 3.412e-6**, therefore **<3%**.
- Exact AD versus central difference: **1.425e-6 / 4.687e-6**, therefore **<3%**.
- Archived ledger internal reproduction: **0.0 difference**, therefore **<3%**.

**Disposition: request changes to the original transfer claim.** Keep the archived L=120 measurements, but replace the periodic saved-byte extrapolation with a SUBOFF-specific measurement/model and gate BF16 recommendations on dtype support. The original ledger's `--check` passes because it verifies internal consistency only; it cannot detect this domain-transfer error.

## 8. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/theme-adapp-1229-2143-29_suboff_saved_bytes_audit.py \
  --output docs/theme-adapp-1229-2143-29/theme-adapp-1229-2143-29_results.json \
  --table docs/theme-adapp-1229-2143-29/theme-adapp-1229-2143-29_results.table.md
PYTHONPATH=$PWD/src python3 tools/theme-adapp-1229-2143-29_suboff_saved_bytes_audit.py \
  --check --rerun --output docs/theme-adapp-1229-2143-29/theme-adapp-1229-2143-29_results.json
PYTHONPATH=$PWD/src pytest -q tests/test_theme_adapp_1229_1759_53_scale_ledger.py tests/test_theme-adapp-1229-2143-29_suboff_saved_bytes_audit.py
```
