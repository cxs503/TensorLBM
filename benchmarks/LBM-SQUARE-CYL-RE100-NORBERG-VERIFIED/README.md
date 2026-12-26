# Re=100 square-cylinder evidence archive

The [historical verdict](verdict.json) reports Cd = 1.5093 and St = 0.1492
from an earlier run. Its stated 8% comparison uses Cd = 1.48 and the 2D
numerical reference St = 0.147. The [case specification](case.json) records
those references and the parameters.

The [independent audit](audit.json) and its [report](../../docs/m35449/report.md)
record a failed independent replay. The cluster staging directory denied
access, and the local CPU attempt did not reach the scoring window. The
independent audit has no measured Cd or St. The archived run's `results.json`,
`series.npz`, and `field.npz` are absent from the tracked tree. Current
scientific acceptance remains open.

The original command is recorded in [the archived verdict](verdict.json).
To use a separate output directory for a future replay, keep the published
case parameters and pass an explicit destination.

```sh
PYTHONPATH=src python benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/run.py \
  --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/case.json \
  --out outputs/square_cyl_re100_norberg
```
