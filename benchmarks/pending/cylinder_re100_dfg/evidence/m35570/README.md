# DFG 2D-2 lift isolation evidence (m35570)

The [mission report](../../../../../docs/m35570/m35570_report.md) and
[original replay instructions](../../../../../docs/m35570/README.md) describe
the estimator and window sensitivity study submitted in [#3893](https://github.com/cxs503/TensorLBM/pull/3893).
The [intake ledger](../../../../../docs/architecture/migrations/m35570-dfg-evidence-intake-2026-12-27.json)
records the original files, checksums, stable paths and offline replay command.

A local CPU rescore of the submitted force histories reproduced lift errors of
+4.74% for the long D40 history, +7.95% at D48, and +1.63% for the separate
lower-velocity D40 history. All 15 existing isolation tests passed. The rescore
did not advance the solver.

The study's 15% lift criterion and the lower-velocity result have their own
scope. The original-velocity D48 result exceeds 5%, and the
[frozen four-metric matrix](../../../../validation_matrix/BENCHMARK_REF_VS_GOT.md)
still records a failed comparison. Current scientific acceptance remains
unevaluated. The [proposed changes](../../../../../docs/m35570/RECOMMENDED_CASE_FIX.md)
remain review material.
