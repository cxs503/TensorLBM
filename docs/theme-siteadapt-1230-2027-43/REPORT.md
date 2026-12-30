# T08 residual witness audit — implementation complete, pending independent verification

## 1. Case and contract

The T08 GEMM microbenchmark protects the throughput evidence used by the SUBOFF production fast path. The audited parent gate compared throughput but did not require the full baseline label set, did not enforce witness metadata, and accepted a non-finite tolerance. The parent benchmark witnessed only the final timed iteration. A state-dependent kernel could therefore skip earlier timed products and still pass.

The seven labels are FP64 at 64/128/256 cubic shapes, BF16 at 64/128, and FP16 at 64/128. The strict contract requires exact label coverage, unique rows, a successful probe, a successful independent reference check for every timed iteration, and throughput recomputed from shape, iteration count, and elapsed time.

## 2. Method

Each timed iteration draws fresh seeded inputs, times only `torch.matmul`, and then compares the output with an independent float64 `torch.einsum` reference using relative L2 error. Input generation and reference evaluation are outside the timed region. The strict gate validates schema, types, finite values, label completeness, witness completeness, and workload/throughput consistency before applying the predeclared 40% regression tolerance.

The audit injects seven predeclared gate mutations and one state-dependent kernel fault. It also runs the real kernel on seven labels with two seeds and injects a consistent 50% slowdown by doubling recorded elapsed time and halving throughput.

## 3. Results

| Predeclared mutation | Old gate ok | Strict gate rejected |
|---|---:|---:|
| empty_results | True | True |
| omit_6_of_7 | True | True |
| duplicate_label | True | True |
| witness_false | True | True |
| missing_metadata | True | True |
| nan_tolerance | True | True |
| inconsistent_throughput | True | True |

Summary: old gate false accepts **7/7**; strict gate rejects **7/7**. The state-dependent kernel is accepted by the old last-iteration witness (**1/1**) and rejected by the strict per-iteration witness (**1/1**). In that fault, the strict runner records 1 witnessed timed iteration and 9 failed timed iterations.

Real-kernel controls: **14/14** rows pass every-iteration witness. A consistent 50% slowdown produces **7/7** regressions.

| Label | Seed | Iterations | Witnessed | Max rel L2 | Tolerance | GFLOPS |
|---|---:|---:|---:|---:|---:|---:|
| FP64_64x64x64 | 20261230 | 3 | 3 | 0.000e+00 | 1.000e-05 | 5.544266 |
| FP64_128x128x128 | 20261230 | 3 | 3 | 0.000e+00 | 1.000e-05 | 2.428394 |
| FP64_256x256x256 | 20261230 | 3 | 3 | 0.000e+00 | 1.000e-05 | 6.084227 |
| BF16_64x64x64 | 20261230 | 3 | 3 | 1.679e-03 | 5.000e-02 | 1.805801 |
| BF16_128x128x128 | 20261230 | 3 | 3 | 1.657e-03 | 5.000e-02 | 1.973083 |
| FP16_64x64x64 | 20261230 | 3 | 3 | 2.085e-04 | 5.000e-03 | 0.585776 |
| FP16_128x128x128 | 20261230 | 3 | 3 | 2.109e-04 | 5.000e-03 | 0.600410 |
| FP64_64x64x64 | 20261231 | 3 | 3 | 0.000e+00 | 1.000e-05 | 5.755115 |
| FP64_128x128x128 | 20261231 | 3 | 3 | 0.000e+00 | 1.000e-05 | 2.606212 |
| FP64_256x256x256 | 20261231 | 3 | 3 | 0.000e+00 | 1.000e-05 | 5.859444 |
| BF16_64x64x64 | 20261231 | 3 | 3 | 1.673e-03 | 5.000e-02 | 1.749487 |
| BF16_128x128x128 | 20261231 | 3 | 3 | 1.668e-03 | 5.000e-02 | 1.978152 |
| FP16_64x64x64 | 20261231 | 3 | 3 | 2.128e-04 | 5.000e-03 | 0.590251 |
| FP16_128x128x128 | 20261231 | 3 | 3 | 2.109e-04 | 5.000e-03 | 0.502275 |

## 4. Figure

The platform report embeds a bar chart generated from `evidence.json`: old-gate false accepts versus strict-gate rejections for the seven mutations, plus the stateful-kernel old/new witness outcome. The chart is a visualization of the JSON counts, not an independent data source.

## 5. Notes and limitations

- Throughput is hardware-specific; no cross-hardware speedup is claimed.
- The independent numerical reference is float64 einsum. No physical experiment is used, so SUBOFF drag error is not evaluated here.
- The audit demonstrates evidence-integrity behavior only. It does not establish engineering availability or replace professional review.
- The stateful fault is an authorized in-process counterexample and is never enabled in production code.

## 6. Error judgment

The maximum real-control relative L2 error against the independent float64 reference is **1.679e-03**, which is **<3%: True**. This is a numerical witness error, not a SUBOFF physical-error bound. Physical error versus experiment is not applicable because this task audits infrastructure evidence rather than a flow solution.

Disposition: **implementation complete, pending independent verification**. No predeclared threshold was relaxed.
