# CPU GEMM microbenchmark cross-run regression gate

- status: `PASS`
- compared routes: 12 (skipped 6)
- regressed: 0, improved: 0, stable: 12
- thresholds: max_ratio=1.25, min_delta_ns=50000, require_disjoint=True
- median ratio range: 0.8355 .. 0.9944 (median 0.9873)
- note: reports come from different commits

| precision | shape | route | base median (ns) | cand median (ns) | ratio | delta (ns) | base range (ns) | cand range (ns) | verdict |
|---|---|---|---:|---:|---:|---:|---|---|---|
| bf16_fp32_accum | [19, 518, 257] | sme_bf16_fp32_accum | - | - | - | - | - | - | SKIPPED |
| bf16_fp32_accum | [19, 518, 257] | torch_bf16 | 2560980 | 2545250 | 0.9939 | -15730 | 2554720-2601070 | 2537340-2568380 | STABLE |
| bf16_fp32_accum | [19, 518, 257] | torch_fp32_accum | 856630 | 849150 | 0.9913 | -7480 | 851120-868380 | 847980-856880 | STABLE |
| bf16_fp32_accum | [27, 29, 257] | sme_bf16_fp32_accum | - | - | - | - | - | - | SKIPPED |
| bf16_fp32_accum | [27, 29, 257] | torch_bf16 | 230260 | 228940 | 0.9943 | -1320 | 229680-235380 | 228740-229650 | STABLE |
| bf16_fp32_accum | [27, 29, 257] | torch_fp32_accum | 66500 | 66130 | 0.9944 | -370 | 66090-67490 | 65780-66710 | STABLE |
| bf16_fp32_accum | [64, 64, 64] | sme_bf16_fp32_accum | - | - | - | - | - | - | SKIPPED |
| bf16_fp32_accum | [64, 64, 64] | torch_bf16 | 287450 | 283480 | 0.9862 | -3970 | 284190-289190 | 283200-284390 | STABLE |
| bf16_fp32_accum | [64, 64, 64] | torch_fp32_accum | 74820 | 74380 | 0.9941 | -440 | 74370-74990 | 74210-74910 | STABLE |
| fp64 | [19, 19, 257] | small_k | 75240 | 62860 | 0.8355 | -12380 | 62860-82620 | 60500-78730 | STABLE |
| fp64 | [19, 19, 257] | sme_f64 | - | - | - | - | - | - | SKIPPED |
| fp64 | [19, 19, 257] | torch_mm | 40940 | 36590 | 0.8937 | -4350 | 38590-44480 | 36290-40120 | STABLE |
| fp64 | [19, 19, 1024] | small_k | 146640 | 144950 | 0.9885 | -1690 | 146110-150820 | 144260-146130 | STABLE |
| fp64 | [19, 19, 1024] | sme_f64 | - | - | - | - | - | - | SKIPPED |
| fp64 | [19, 19, 1024] | torch_mm | 137230 | 132770 | 0.9675 | -4460 | 134840-147790 | 132310-133540 | STABLE |
| fp64 | [27, 19, 257] | small_k | 80950 | 79140 | 0.9776 | -1810 | 78980-82890 | 78300-81210 | STABLE |
| fp64 | [27, 19, 257] | sme_f64 | - | - | - | - | - | - | SKIPPED |
| fp64 | [27, 19, 257] | torch_mm | 48380 | 47210 | 0.9758 | -1170 | 47760-49570 | 46680-47440 | STABLE |
