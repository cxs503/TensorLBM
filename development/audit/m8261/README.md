# Historical campaign report tooling — m8261

help; root path corrected; original campaign input JSON and referenced figure files not supplied. The preserved script is historical tooling, not a supported current solver entry. No platform credentials were used, no public report posted. Historical path literals and unavailable artifact locations are retained; see the migration ledger.

- [Historical report helper](post_invariance_report.py)
- [Published report](../../../docs/INVARIANCE_CERTIFICATION.md)
- [Original object provenance and path ledger](../../../docs/architecture/migrations/historical-campaign-report-script-handoff-2026-11-28.json)

## P170W2-N08 campaign files

- [Campaign driver](run_invariance_campaign.py)
- [Figure generator](make_invariance_figures.py)
- [Report renderer](make_invariance_doc.py)
- [Toolchain migration ledger](../../../docs/architecture/migrations/p170w2-n08-invariance-tools-2026-12-12.json)

From the repository root, use `python development/audit/m8261/run_invariance_campaign.py --help` for the archived driver. The historical input and output directory is `artifacts/invariance/P170W2-N08/`. The original campaign JSON and four linked figures are unavailable in the tracked main tree. Full campaign replay remains pending.
