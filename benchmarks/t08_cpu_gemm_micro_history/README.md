# T08 CPU GEMM microbenchmark

Run from the repository checkout with the canonical package installed or `PYTHONPATH=src`.

```bash
PYTHONPATH=src python benchmarks/t08_cpu_gemm_micro_history/theme_siteadapt_t08_micro.py --out /tmp/tensorlbm-t08-micro.json
```

The [JSON schema](theme_siteadapt_t08_micro.schema.json) is stored with the runner.
The [archived report](../../docs/evidence/theme_siteadapt_t08/summary.md) records the original invocation, measurements and environment.

The [cross-run comparison report](../../docs/theme_siteadapt_1229_1902_15_t08_regression_gate/REPORT.md) records the independent timing comparisons. The [replay command](../../tools/theme_siteadapt_1229_1902_15_t08_regression_evidence.py) now invokes the case-owned runner.

The [native FLOP-accounting replay](replays/2026-12-31-t08-flop-accounting.json)
records measured steps per second and separates the theoretical GFLOPS
conversion for the grid-8 CPU run. It also links through the case manifest to
the original #4645 correction and tests.
