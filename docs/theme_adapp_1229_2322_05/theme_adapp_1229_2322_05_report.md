# DONE — MRT/cumulant AD microbenchmark: 8 arms, 20 FD gates, 1.13 s

## 1. Case and physical scope

This task benchmarks one differentiable D3Q19 step with MRT and cumulant collision operators. The eight arms cross eager/GEMM implementations, MRT/cumulant collisions, and periodic/soft-solid geometry. All states and parameters are FP64. The default case is an 8×8×8 grid with tau=0.9, MRT s_e=1.19, and cumulant omega_even=1.1.

## 2. Method

- Timing: one warmup followed by five repeats; forward includes autograd graph construction and the scalar objective; backward starts after the forward graph exists.
- Correctness: four GEMM arms are compared with their matching eager forward; all eight arms check tau and rate directions, and soft arms also check the weight direction, against centred finite differences.
- Negative control: a 1% rate perturbation must change the output by more than 1e-10 in relative max norm.
- Regression: an optional same-configuration baseline compares all 8×3=24 median latencies and rejects any ratio above 1.35. The recorded real baseline replay produced 24/24 rows and passed with worst ratio 1.001600; the adversarial test scales the baseline by 0.5 and verifies rejection of all 24 rows at ratio 2.0.
- Evidence: raw samples, medians, MLUPS, derived ratios, directional derivatives, and pass flags are written to JSON and validated by both a strict Python validator and JSON Schema.

## 3. Results

- Benchmark wall time: 1.132053 s (budget 10 s).
- Maximum GEMM/eager forward relative max error: 1.124e-16 (tolerance 1e-12).
- Maximum directional AD/FD relative error: 5.283e-08 (tolerance 1e-6).
- Minimum negative-control relative difference: 6.430e-04 (required >1e-10).
- Tests: 120 passed, 0 failed, 0 skipped.

| workload | forward ms | backward ms | total ms | total MLUPS | total latency vs eager |
|---|---:|---:|---:|---:|---:|
| eager_mrt_periodic | 4.402480 | 7.604450 | 12.005250 | 0.042648 | 1.000 |
| eager_mrt_soft | 4.789580 | 8.299970 | 13.089550 | 0.039115 | 1.000 |
| eager_cumulant_periodic | 6.138460 | 9.685950 | 15.834470 | 0.032335 | 1.000 |
| eager_cumulant_soft | 6.682170 | 10.450500 | 17.118570 | 0.029909 | 1.000 |
| gemm_mrt_periodic | 5.396900 | 5.251960 | 10.639580 | 0.048122 | 0.886 |
| gemm_mrt_soft | 6.260380 | 6.228300 | 12.588010 | 0.040674 | 0.962 |
| gemm_cumulant_periodic | 7.118270 | 7.313150 | 14.430880 | 0.035479 | 0.911 |
| gemm_cumulant_soft | 7.964930 | 8.311700 | 16.275950 | 0.031457 | 0.951 |

## 4. Figures

No field plot is supplied because this is a timing and derivative microbenchmark, not a spatial flow simulation. The primary evidence is the numeric table and raw JSON samples; a cloud map would not add information about the measured latency or gradient gates.

## 5. Notes and limitations

- The eager and GEMM arms intentionally use the same collision kernel; the comparison isolates the differentiable step, streaming, soft-solid, and autograd-path overhead rather than re-auditing collision algebra.
- The 8×8×8 CPU case is a CI microbenchmark. It does not establish production-grid throughput, memory scaling, or accelerator performance.
- Timings are medians of five repeats after one warmup. They are suitable for regression detection on a fixed environment, not for cross-hardware ranking.
- The soft weight is a smooth random field; hard masks and boundary closures are outside this microbenchmark.

## 6. Error judgment

- Internal forward parity: all four errors are below 1e-12, hence below 3%.
- Internal AD/FD agreement: all 20 directional errors are below 1e-6, hence below 3%.
- Experimental accuracy: no experimental reference is used by this task, so no claim of <3% versus experiment is made.
- Disposition: all predeclared gates pass; independent review is still required.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_2322_05_mrt_cumulant_micro.py \
  --out docs/theme_adapp_1229_2322_05/theme_adapp_1229_2322_05_results.json \
  --markdown-out docs/theme_adapp_1229_2322_05/theme_adapp_1229_2322_05_results.md
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme_adapp_1229_2322_05_mrt_cumulant_micro.py \
  tests/test_theme_adapp_1229_1635_90_mrt_cumulant_ad.py \
  tests/test_theme_adapp_1229_2133_20_ad_step_micro.py
```

Evidence commit: `24b395fa37eb078a362605ab1b52ab53610d4334`.
