# P151-N01 D3Q27 campaign report generator

The [published report](../../../docs/P151_N01_D3Q27_VALIDATION.md) records compact-grid sphere and
Taylor–Green diagnostic results. It leaves production-grid drag and
convergence validation pending. The report generator includes literal
status strings. Its historical labels describe the campaign and need
independent evidence for any current acceptance decision.

From the root of a checkout, the historical command uses the canonical package.

```bash
PYTHONPATH=src python development/verification/p151_n01_d3q27/p151_n01_report.py
```

Its working-directory-relative `runs/` and `figures/` outputs are described in
the [migration ledger](../../../docs/architecture/migrations/p151-n01-d3q27-report-2026-12-13.json). The original JSON and both PNGs
are absent in the inspected main tree. The generator was checked by importing
it on CPU. It was not executed to produce new results in this migration.
