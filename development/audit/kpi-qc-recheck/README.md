# KPI-QC-RECHECK figure generator

This renderer supports the [published independent audit](../../../docs/KPI-QC-RECHECK_independent_audit.md).
The existing audit engine, its validation matrix, the published report and
its figure stay at their established paths. The original renderer input
`artifacts/validation_matrix_independent_audit.json` is absent from the
inspected Git tree. The published figure retains its original bytes.

From the repository root, use a scratch directory to review the current
tracked evidence without replacing the published figure.

```sh
scratch=$(mktemp -d)
python benchmarks/validation_matrix/independent_audit.py --json "$scratch/audit.json"
python development/audit/kpi-qc-recheck/make_kpi_qc_recheck_figures.py \
    --audit "$scratch/audit.json" --out "$scratch/audit.png"
```

The default input and output remain the original repository-relative paths.
The renderer's historical SUBOFF annotations remain as written. Its output
visualizes the declared audit input and carries no new scientific verdict.
