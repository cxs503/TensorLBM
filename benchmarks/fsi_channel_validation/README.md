# Channel FSI validation gates

These manifests apply to the [flag-flapping](../../examples/benchmark_flag_flapping.py)
and [Turek–Hron](../../examples/benchmark_turek_hron.py) examples. Run the
evaluators on actual completed histories and retain the associated artifacts.

| Manifest | Consumer |
| --- | --- |
| [KPI baselines](config/fsi_kpi_baselines.json) | [FSI KPI evaluator](evaluate_fsi_kpis.py), default `--baseline` |
| [Observable-run gate](config/fsi_observable_run_gate.json) | [Benchmark gate evaluator](../../tools/evaluate_benchmark_gate.py), explicit `--manifest` |
| [Regression gate](config/fsi_regression_gate.json) | [Benchmark gate evaluator](../../tools/evaluate_benchmark_gate.py), explicit `--manifest` |

Run from the checkout root with an output directory containing the completed
`flag_flapping/` and `turek_hron/` histories.

```bash
python tools/evaluate_benchmark_gate.py --artifacts outputs/fsi --manifest benchmarks/fsi_channel_validation/config/fsi_observable_run_gate.json --report outputs/fsi/observable-gate.json
python benchmarks/fsi_channel_validation/evaluate_fsi_kpis.py --artifacts outputs/fsi --report outputs/fsi/kpi-gate.json
```

The [migration ledger](../../docs/architecture/migrations/fsi-benchmark-gate-tools-2026-12-15.json)
records the original entry points and the compatibility results.
