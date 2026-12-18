# Symmetric two-layer MCMP Poiseuille flow

This D2Q9 Shan–Chen multicomponent case uses equal kinematic viscosities
and starts the interface halfway between the walls. The [case settings](case.json)
retain the original design. The [analytic reference](ref.json) and runner use
the calibrated halfway wall separation of 31 lattice spacings.

```bash
PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-F05/run.py --steps 30000 --out runs/mcmp_poiseuille_f05_r3_fixed.json
```

The [historical verdict](verdict.json) records a transverse spurious-current
ratio of 0.279 against a limit of 0.005. The original raw run is unavailable
in the tracked tree. Current scientific acceptance is unevaluated. The
[off-centre case](../LBM-MCMP-POISEUILLE/benchmark_case.json) has a separate
geometry and verdict.

The [migration ledger](../../docs/architecture/migrations/m30679-mcmp-f05-evidence-intake-2026-12-08.json)
records the retained file checksums and the analytic input used by the older
velocity-mixing report.
