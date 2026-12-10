# Couette–Poiseuille verification evidence

The [published tutorial](../../../docs/benchmarks/tutorials/couette_poiseuille.md)
documents the original [archived case](result.json). The two-grid follow-up
keeps three separate records.

| Case at H=16 and H=32 | Analytic criterion | Recorded evidence |
| --- | --- | --- |
| Aligned driving, float64 | Peak at `y/H = 3/4`, error below `1e-5` | [Matched peak](evidence/matched_peak_fp64.json) |
| Opposing driving, float64 | One interior zero at `y/H = 5/6`, error below `0.005` | [Counterflow](evidence/counterflow.json) |
| Balanced driving, float64 | Signed normalized fluxes approach `+4/27` and `-4/27`, max error below `0.005` | [Zero flux](evidence/zero_flux.json) |

```sh
PYTHONPATH=src python benchmarks/verified/couette_poiseuille/verify_counterflow.py /tmp/counterflow.json
PYTHONPATH=src python benchmarks/verified/couette_poiseuille/verify_zero_flux.py /tmp/zero_flux.json
```

The [CI and replay record](../../../docs/architecture/migrations/couette-poiseuille-evidence-replay-2026-12-10.json)
pins the source revision, original hashes, replay parameters and outcome for these six runs.
