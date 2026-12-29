# Phase-field MCMP Poiseuille Round 2

The [case record](benchmark_case.json) links the three partial m29206 audit
receipts, the m29466 report and the separate Round 1 reference. The historical
reports retain their original URLs and record their original invocations.

Run the [campaign](xval_phasefield_mcmp_poiseuille_r2.py) from the repository
root with CPU PyTorch, NumPy and Matplotlib installed. An optional positional
argument selects an arm, for example `D_round1_binding`. Use no arm arguments
for the full campaign.

```bash
PYTHONPATH=src python benchmarks/cross_validation/phasefield_mcmp_poiseuille_round2_audit/xval_phasefield_mcmp_poiseuille_r2.py
python benchmarks/cross_validation/phasefield_mcmp_poiseuille_round2_audit/render_phasefield_mcmp_poiseuille_r2_doc.py
```

The [renderer](render_phasefield_mcmp_poiseuille_r2_doc.py) reads
`runs/phasefield_mcmp_poiseuille_r2/results.json` and requires all four arms.
It writes `docs/XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE_R2.md`. The original full
m23120 result and the reported m29466 results and figures are unavailable.
The three tracked audit receipts cover only their individual probes.

See the [migration and compatibility ledger](../../../docs/architecture/migrations/phasefield-poiseuille-round2-entrypoints-2026-12-29.json).
