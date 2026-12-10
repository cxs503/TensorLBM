# Re=1000 sphere drag

The [published report](REPORT.md), [verdict](verdict.json) and [analysis](../../docs/m31247/analysis.md)
record the m31247 cluster claim. The historic summary yields a drag error of
+0.47% against the 8% gate. The two window endpoints in that verdict both name
the first sample. The original cj9832 history and plots are unavailable.

The [case specification](case.json) calls for float64. The present runner produces
float32 populations. A [real 10-step CPU smoke run](evidence/cpu-cli-smoke-2026-12-11.json)
exercises the output format and is graded INCOMPLETE. The current scientific case
remains unevaluated.

To inspect a raw result, run `gen_verdict.py --result PATH`. New verdicts
and reports go under `runs/sphere_drag_sn_re1000_verdict/` by default.
The [migration ledger](../../docs/architecture/migrations/m31247-sphere-evidence-2026-12-11.json) records both the original and current evidence.
