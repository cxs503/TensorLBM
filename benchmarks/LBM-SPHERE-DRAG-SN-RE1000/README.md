# Re=1000 sphere drag

The [published report](REPORT.md) and [verdict](verdict.json) retain the
m31324 receipt for cluster job cj10032. It reports a drag error of +0.47%
against the 8% gate and a window of steps 2450–3000. The raw history and
plots for this job are unavailable.

The earlier [m31247 report](evidence/m31247-cj9832/REPORT.md),
[verdict](evidence/m31247-cj9832/verdict.json), and
[analysis](../../docs/m31247/analysis.md) describe cj9832. Its recorded
window names the first sample twice. Its raw history and plots are also
unavailable.

The [case specification](case.json) calls for float64. The present runner produces
float32 populations. A [real 10-step CPU smoke run](evidence/cpu-cli-smoke-2026-12-11.json)
exercises the output format and is graded INCOMPLETE. The current scientific case
remains unevaluated.

To inspect a raw result, run `gen_verdict.py --result PATH`. New verdicts
and reports go under `runs/sphere_drag_sn_re1000_verdict/` by default.
The [migration ledger](../../docs/architecture/migrations/m31247-sphere-evidence-2026-12-11.json) records both the original and current evidence.
