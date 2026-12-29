# Historical m8462 acoustic impedance lining campaign

The [published acoustic lining report](../../../docs/acoustic_impedance_lining_20261109.md)
documents the campaign and its acceptance criteria. The [historical runner](run_acoustic_lining_m8462.py)
imports the maintained TensorLBM solver from the same checkout.

Run from the repository root with Python, NumPy, SciPy and Matplotlib installed.

```bash
python development/verification/acoustic-impedance-lining-m8462/run_acoustic_lining_m8462.py --help
python development/verification/acoustic-impedance-lining-m8462/run_acoustic_lining_m8462.py
```

The runner supports `--quick` for fewer sweep points and writes
`artifacts/acoustic_lining_m8462/report.json` and `artifacts/acoustic_lining_m8462/figs/`.
The original machine-readable report and figures are absent from the tracked
tree. The historical published figures and comparison claims are recorded in
the report text. A later run needs the original experimental and literature
references to evaluate the gates that the report leaves open.

[Migration ledger](../../../docs/architecture/migrations/acoustic-impedance-lining-m8462-placement-2026-12-29.json).
