# Machine-asserted cross-validation gate

The [original m29203 report](m29203_original_report.md) documents the gate merged in [PR #3179](https://github.com/cxs503/TensorLBM/pull/3179). The archived fast run covered five cases. The original report separately records the divergent n=65 cavity arm.

From the repository root, run `make xval-gate` or use the runner directly:

```bash
PYTHONPATH=src python benchmarks/cross_validation/xval_machine_assertion_gate/run_xval.py \
  --cases fast --out artifacts/ci/xval_gate
```

Without `--out`, the maintained runner writes to ignored `outputs/xval_machine_assertion_gate/`. The [original command](../../../benchmarks/cross_validation/xval_machine_assertion_gate/xval_history/XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/README.md) remains available and keeps its historical default. CI and `make xval-gate` continue to use `artifacts/ci/xval_gate` explicitly. The [migration receipt](../../../docs/architecture/migrations/xval-gate-output-authority-2026-12-16.json) records the compatibility replay.

The [original machine results](artifacts/results.json) and [metrics table](artifacts/kpi.csv) match the SHA-256 values in the [cj6949 receipt](artifacts/provenance.json). The receipt names a staged worktree base and lists figures absent from the tracked campaign. This migration preserves those original bytes. Current scientific acceptance has not been evaluated.
