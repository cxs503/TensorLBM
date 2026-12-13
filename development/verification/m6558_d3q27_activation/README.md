# Mission 6558 D3Q27 activation report tools

The [published report](../../../docs/D3Q27_ACTIVATION.md) records the
historical sphere, shear-wave, Taylor–Green and lattice-moment comparison.
The maintained [validation suite](../../../benchmarks/d3q27_validation_suite.py)
still owns the numerical run. The original machine-readable report is
absent from the inspected tree.

From the repository root, render an existing suite record to scratch.

```sh
python development/verification/m6558_d3q27_activation/make_d3q27_activation_report.py \
    /path/to/d3q27_validation_report.json /tmp/d3q27_activation_review.md
python development/verification/m6558_d3q27_activation/make_platform_report_d3q27.py \
    --input /path/to/d3q27_validation_report.json --out /tmp/d3q27_payload_review.json
```

The payload contains historical mission prose. A newly rendered payload is
an offline compatibility output. Published files and scientific acceptance
must be evaluated against the original or a separately qualified full run.

[Relocation receipt](../../../docs/architecture/migrations/m6558-d3q27-report-tools-2026-12-13.json)
