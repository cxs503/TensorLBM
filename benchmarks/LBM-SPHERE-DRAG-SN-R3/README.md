# Sphere drag at Re=100

**Current scientific acceptance is unevaluated. The specified CPU rerun is outstanding.**

The archived [CUDA results](results.json), [sample history](cd_history.json)
and [original CUDA verdict](verdict.json) are the evidence for the reported
CUDA run. An offline reconciliation reproduces the final 24-sample averages
for drag and force and the 2.765% relative error against the case reference.

The [m35671 audit](audit.json) records discrepancies from another worktree
and describes cluster checkout and permission failures on the CPU rerun.
The archived CUDA files on the source main revision contain a different,
internally consistent result. Access to the earlier worktree and independent
confirmation of cluster provenance are still outstanding.

The [case specification](case.json) retains the CPU command and tolerance.
Use an explicit `--out_dir` under `outputs/` for a new run. The
[reconciliation ledger](../../docs/architecture/migrations/sphere-r3-evidence-reconciliation-2026-12-28.json)
records the original hashes, sampling window and scope. The
[registry manifest](benchmark_case.json) links the original artifacts by role.
