# m5113 card-interference report renderer

[The historical report](../../../../docs/card_probe_report.md) keeps its
published URL. The [renderer](card_probe_figures.py) reads the original timing
JSON and field snapshots from `artifacts/` and writes under `figures/` and
`docs/`. The original timing JSON and field snapshots are absent from the
inspected Git tree.

The [timing driver](../../../../scripts/card_interference_probe.py) and
[snapshot driver](../../../../scripts/card_probe_field_snapshot.py) remain at
their existing paths pending a hardware-backed compatibility check. The
[migration ledger](../../../../docs/architecture/migrations/m5113-in38-n04-report-renderers-2026-12-15.json)
records the renderer's original source and the path checks.
