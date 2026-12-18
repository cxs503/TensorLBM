# Cavity CPU software baseline

Run from the repository root.

```sh
PYTHONPATH=src python benchmarks/cross_validation/cavity_cpu_baseline_reference/run_xval.py
```

The command compares a Re=100, 33×33, 300-step CPU run against the committed
[Test reference](../../../tests/reference/cavity_re100_nx33_u0.1_s300.npz).
Use `--out` to choose the output directory. The default is
`outputs/cavity_cpu_baseline_reference/`. With `--generate`, the default
destination is `candidate_baseline.npz` within the output directory.

The [m29177 regression](evidence/m29177/baseline_regression.json) and the
[m29402 audit replay](evidence/m29402/baseline_regression.json) reported PASS.
Their distinct original files are preserved. A later [recorded CPU replay](../../../docs/architecture/migrations/concurrent-xval-evidence-2026-12-02.json) had
1,288 pointwise violations and a maximum absolute error of 6.556510925292969e-07.
The [migration ledger](../../../docs/architecture/migrations/cavity-cpu-baseline-handoff-2026-12-03.json) records the exact files,
the untracked original figure, and the original paths. The
[pinned historical runner](https://github.com/cxs503/TensorLBM/blob/fd0beadb2ea73a3c4a6945b0c3352b2db2c32d4f/xval/XVAL-LBM-PYTEST-BASELINE-REFERENCE/run_xval.py)
preserves the command cited in the original audit.
