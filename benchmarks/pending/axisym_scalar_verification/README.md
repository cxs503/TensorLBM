# Axisymmetric scalar verification (pending)

This directory is a formal **pending** Benchmark intake. It is not a verified
case and does not supply a current scientific acceptance result.

The maintained runner is `run_p491.py`. The concurrent delivery that added it
did not commit a `result.json`, raw outputs, logs, environment capture, figures,
or an independently reviewed verdict. No scientific replay is performed by the
repository-governance recovery that registered this directory.

The delivery also contains an unresolved acceptance-definition conflict: the
runner applies a `1e-12` mass-drift gate while three corresponding test
assertions apply `1e-3` (and one failure message still names `1e-12`). This
recovery does not choose or change a scientific threshold; the discrepancy must
be resolved by the independent review before promotion.

Before promotion, run the complete declared campaign in a documented execution
environment, preserve the exact current-run artifacts and checksums, review the
reference definitions and acceptance thresholds independently, and pass all
applicable checks on the exact promotion commit. Historical, queued, empty, or
self-described results are not acceptance evidence.
