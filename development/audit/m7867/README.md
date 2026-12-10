# Historical campaign report tooling — m7867

help; root path corrected; original report.json and figure bundle not supplied. The preserved script is historical tooling, not a supported current solver entry. No platform credentials were used, no public report posted. Historical path literals and unavailable artifact locations are retained; see the migration ledger.

- [Historical report helper](n10_publish_report.py)
- [Unchanged existing report](../../../docs/scalar-transport-verification-n10.md)
- [Original object provenance and path ledger](../../../docs/architecture/migrations/historical-campaign-report-script-handoff-2026-11-28.json)

## N10 aggregation and rendering

- [Scalar-transport report assembly](n10_scalar_transport_face.py) reads the original per-item run directories provided with `--merges`. Install TensorLBM or set `PYTHONPATH=src` from the repository root.
- [Markdown renderer](n10_write_docs.py) reads the original `report.json`. Pass an explicit `--out` for a replay to preserve the published report.
- [Migration ledger](../../../docs/architecture/migrations/m7867-n10-scalar-tools-2026-12-09.json) records both old paths and the original data still needed for replay.
