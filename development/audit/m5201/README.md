# Historical campaign report tooling — m5201

archive-only, main would publish; original sweep_results.json and figure bundle not supplied. The preserved script is historical tooling, not a supported current solver entry. No platform credentials were used, no public report posted. Historical path literals and unavailable artifact locations are retained; see the migration ledger.

- [Historical report helper](post_curved_wall_report.py)
- [Unchanged existing report](../../../docs/curved_wall_force_scaling_in19_t1.md)
- [Original object provenance and path ledger](../../../docs/architecture/migrations/historical-campaign-report-script-handoff-2026-11-28.json)

## IN19-T1 campaign tools

- [Campaign driver](run_curved_wall_force_scaling.py)
- [Report and figure renderer](make_curved_wall_report.py)
- [Toolchain migration ledger](../../../docs/architecture/migrations/in19-t1-curved-wall-toolchain-2026-12-12.json)

The archived driver exposes its original subcommands with `python development/audit/m5201/run_curved_wall_force_scaling.py --help` from the repository root. The recorded original output directory is `artifacts/curved_wall_force_scaling/`. This tracked revision lacks the original sweep JSON, individual run JSON, and the five figures linked from the report.
