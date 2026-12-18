# P127W2-N04 compressible-flow comparison

The [original airfoil and sonic-boom report](../../../docs/P127W2_N04_COMPRESSIBLE_BOOM.md)
covers the NACA0012 and Ackeret campaign. This is the second P127W2 attempt
with a body-fitted Euler driver. See the
[migration ledger](../../../docs/architecture/migrations/p127w2-n04-compressible-boom-toolchain-2026-12-11.json)
for the six original figures and checksums.

Run from the repository root with the development dependencies installed.

```bash
python benchmarks/cross_validation/p127w2_n04_compressible_boom/run.py --jobs 6
```

The published `scripts/run_p127w2_n04_airfoil_boom.py` command still accepts
the original arguments. The `--reuse` option reads the per-case JSON from
`artifacts/p127w2_n04/` when the complete cached set is present. Otherwise
the driver starts the campaign. New plots are written to
`runs/p127w2_n04/figures/`. The six published figures remain under
`docs/figures/`.

The original report records failures for (a), (d) and (e), and withheld
comparisons for (b) and (c). Criterion (f) passed with the report's stated
grid-convergence caveats. The original raw per-case outputs, field files
and machine-readable summary are absent from the inspected main tree.
Current scientific acceptance is unevaluated.

The [historical report builder](../../../development/verification/p127w2_n04_compressible_boom/publish_p127w2_n04_report.py)
packs the existing report and figures into an offline JSON payload.
