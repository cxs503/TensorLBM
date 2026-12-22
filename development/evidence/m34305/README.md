# m34305 KBC3 reference-data intake

This directory preserves the exact `data/dns_channel_reference.json` asset
introduced by PR #3695.  Its three embedded `sha256` fields are placeholder-like
strings and were not verified against the cited publications.  The tabulated
values therefore are **not accepted DNS evidence** and must not be used to claim
scientific validation.

The submitted `channel_kbc3.py` looks for
`src/data/dns_channel_reference.json`, not the root-level path that was merged.
That loader was already unresolved on the source commit.  The exact submitted
modules and test are quarantined beside the runner under
`development/experiments/m34305/`; this structural recovery neither repairs nor
executes them.

Exact provenance and the main-CI failure that triggered this quarantine are
recorded in
`docs/architecture/migrations/m34305-kbc3-root-recovery-2026-12-22.json`.
