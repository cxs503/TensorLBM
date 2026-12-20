# m33636 oscillating-cylinder mission evidence

This directory preserves the TensorPlatform report payload that PRs #3639 and
#3640 placed at the repository-root path `tmp/report.json`.

The payload records the mission's historical all-case `FAIL` outcome.  Moving
it here does not re-run the solver, validate the parameter interpretation, or
promote the report to current scientific acceptance.  The related raw receipt
is preserved with the registered Benchmark at
`benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/data/t2_root_cause.json`.

The three maintained user examples now write `t2_root_cause.json` to the
caller's working directory.  They no longer depend on a mission-local absolute
checkout or overwrite the tracked audit receipt.

Because `tmp/report.json` was reused by earlier missions, its revision-specific
old/new mapping lives in the m33636 JSON ledger.  The unique-path global CSV
continues to point that old path at the original m26816 archive instead of
silently replacing its provenance.
