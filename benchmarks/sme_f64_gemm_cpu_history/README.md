# SME FP64 GEMM evidence

The [published report](../../docs/gemm_sme.md) describes the native ARM SME
equivalence, kernel microbenchmarks and periodic D3Q19 fast-step measurements.
The recorded fast-step speedup was 0.692× against a 1.5× target. The application
experiment used a periodic grid and did not evaluate production SUBOFF drag.

The [case manifest](benchmark_case.json) indexes all original JSON files.
A local CPU microbenchmark on x86 can check the portable routes and reports
the native SME route as unavailable. The archived ARM measurements retain
their original scope and outcome.
