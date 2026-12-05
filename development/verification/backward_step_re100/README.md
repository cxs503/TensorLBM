# Backward-facing step Re=100 historical visualization

[m22680](../../../docs/CASE_BACKSTEP_FVM_RE100_SUMMARY.md) provides the original
visualization with values embedded in the script. The separate
[m29232 audit](../../../docs/m29232/AUDIT_M22680_BACKSTEP_RE100.md) reads the
tracked [tau-matched result](../../../benchmarks/pending/backward_step/result.json).
The audit distinguishes the registered shear-zero caliper from the stream
function comparison and records the failed steady-state criterion.
The archived m22680 script prints a Richardson intercept of 2.7997 from its
embedded points and displays a separate hard-coded 2.845 in its dashboard.
Both historical values are preserved.

Run the two renderers from the repository root with Python, Matplotlib and NumPy.

```sh
python3 development/verification/backward_step_re100/backstep_grid_convergence.py
python3 development/verification/backward_step_re100/m29232_audit_figure.py
```

New outputs go to `outputs/backward_step_re100/`. The
[case evidence](../../../benchmarks/pending/backward_step/evidence/m29232/audit_benchmark_vs_got.png)
contains the regenerated audit figure. The
[migration ledger](../../../docs/architecture/migrations/backward-step-re100-renderers-2026-12-05.json)
records the original paths and checksums, the offline replay and the unavailable
original outputs.
