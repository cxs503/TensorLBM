# P482-N05 collision stability envelope

The staged benchmark compares predicted and measured stability of D2Q9 BGK
and MRT collision operators. The [published report](../../../docs/P482_N05_collision_stability_envelope.md)
records the original methods, gates and limitations. The
[benchmark record](benchmark_case.json) indexes the code, original scan planes,
measurements, envelope JSON and CSV.

Run from the checkout root using the installed TensorLBM dependencies:

```sh
PYTHONPATH=src python benchmarks/cross_validation/p482_collision_stability_envelope/run.py --stage all --out outputs/p482_n05
```

The runner reuses the computed planes and measurements under its output
directory. Use a separate ignored output directory for each run, as the
full and `--quick` scans use different resolutions.

Use the [historical manifest](../../../development/legacy/TensorLBM/artifacts/p482_n05/MANIFEST.json)
to find the archived evidence. The [recorded envelope](evidence/stability_envelope.json)
is checked by the regression suite from this case. The [fixture ledger](../../../docs/architecture/migrations/p482-collision-envelope-fixture-2026-12-16.json)
records its original Git blob and checksum. The [migration ledger](../../../docs/architecture/migrations/p482-collision-envelope-runner-2026-12-16.json)
records the previous runner path and the replay of the archived inputs.
The original figure is unavailable. The cached-input assembly checks
compatibility of the relocated runner. The full current scientific re-run
remains pending.
