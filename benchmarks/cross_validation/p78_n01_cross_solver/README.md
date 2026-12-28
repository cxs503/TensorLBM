# P78-N01 cross-solver verification

This case compares three discretizations against the Ghia cavity reference
and a manufactured solution. Use the [case launcher](run_cross_solver_verification.py)
from the checkout root with the TensorLBM runtime and SciPy installed.

```sh
python benchmarks/cross_validation/p78_n01_cross_solver/run_cross_solver_verification.py --stage smoke
```

The default result path is `artifacts/cross_solver_verification/cross_solver_verification_report.json`.
The [published report](../../../docs/P78_N01_cross_solver_verification.md)
records C5–C7 passing and C1–C4 missing their historical criteria. The original
per-case results and field arrays are absent from the tracked tree. The
[migration ledger](../../../docs/architecture/migrations/cross-solver-and-flettner-launchers-2026-12-29.json)
records the CLI checks and evidence gaps.
