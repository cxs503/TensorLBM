# Historical lid-wall external-anchor verification (m17147 and m17788)

The original public [independent verifier report](../../../docs/AUDIT_m17147_GAP_PP_2_LID_WALL_DIFF.md)
and [anchor-migration report](../../../docs/ANCHOR_MIGRATION_m17788.md) remain at
their existing URLs. These three historical helper scripts and their two
test loaders were migrated as one dependency group. Canonical implementation
remains under `src/tensorlbm/`. The separately maintained research driver
and later independent verification scripts retain their existing paths.

Compatibility was checked using real before/after targeted tests (13 passed
each), an abbreviated n=65, 200-step actual run, and two figure/one JSON report
outputs generated from identical actual input. See the
[before](compatibility/anchor-n65-before.json) and
[after](compatibility/anchor-n65-after.json) data. Only the three elapsed-time
fields differ. The 15% error criterion was **not** satisfied by this smoke run.
It is not formal scientific evidence and does not recover the original full
n65/n129 artifacts or change historical verdicts.

See the [migration ledger](../../../docs/architecture/migrations/lid-wall-anchor-history-handoff-2026-11-28.json)
for full original object checksums, path-only changes, and output receipts.

## Follow-up handoff (2026-12-01)

The remaining related historical drivers have now moved here without a
single byte of executable change:
[the original lid-wall study](run_gap_pp2_lid_wall_diff.py) and
[the external Ghia anchor study](verify_gap_pp2_ghia_anchor_inversion.py).
The earlier archived scripts still quote original paths as provenance.
The report's active commands use these current paths. The earlier driver has
separate subcommands (e.g. `equiv` and `fdcheck`); its original docstring's
obsolete `all` example is retained only as historical source text.

Separate registry histories preserve the distinction between
[same-chain gradient verification](../../../benchmarks/cross_validation/lid_wall_diff_same_chain_history/README.md)
and [external data inversion](../../../benchmarks/cross_validation/ghia_external_anchor_inversion_history/README.md).
Their short path replays are not recovery of the original full-run assets.
