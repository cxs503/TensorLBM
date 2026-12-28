# Historical report tooling — m5759

Historical CHT campaign publication helper. CLI help is compatible; original artifacts/cht input bundle is not present in tracked main. No invocation of publication or scientific computation. The original filenames and historical references remain discoverable through the checksum ledger. No platform credentials were used, no remote report posted.

- [Preserved historical script](cht_publish_report.py)
- [Existing stable report](../../../docs/CHT_VERIFICATION_LADDER.md)
- [Path/checksum ledger](../../../docs/architecture/migrations/historical-publication-script-handoff-2026-11-28.json)

The [Markdown renderer](cht_report_md.py) is also part of this campaign. Run
`python development/audit/m5759/cht_report_md.py --help` from the checkout to see the published
command's options. It reads `result.json` and `gates_verified.json` from the
artifact directory and writes to the report path supplied with `--out`. The
[renderer handoff ledger](../../../docs/architecture/migrations/m5759-cht-renderer-2026-12-10.json)
records the original hashes, CLI checks and missing campaign inputs.

The [figure generator](generate_cht_figures.py) writes to `outputs/cht-verification/figures/` by default. Use `PYTHONPATH=src python development/audit/m5759/generate_cht_figures.py --help` to see its options. The [tool migration ledger](../../../docs/architecture/migrations/historical-cht-and-compressible-timing-tools-2026-12-14.json) records the figure checks.
