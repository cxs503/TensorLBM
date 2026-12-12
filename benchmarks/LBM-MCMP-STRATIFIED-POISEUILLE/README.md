# Stratified Poiseuille flow

The [original protocol](case.json) describes the Shan–Chen two-component
configuration. Its runner defaults are unchanged. The [m31256 verdict](verdict.json)
and [published figure](../../docs/m31256_fe_migration.png) describe the separate free-energy
configuration with uniform viscosity. The two-layer reference remains the
regression comparison for both configurations.

Run the m31256 driven and static arms with the original 20,000-step duration:

```sh
PYTHONPATH=src python benchmarks/LBM-MCMP-STRATIFIED-POISEUILLE/run.py \
  --ny 49 --tau-f 0.875 --Gx 5e-5 --steps 20000 --static-control \
  --out runs/m31256-governance/fe-20000.json
```

The [fresh CPU replay](evidence/cpu-free-energy-20000-2026-12-10.json) retained the step histories.
The interface, velocities and volume flux pass their published thresholds.
The static spurious current is 0.00107112 against a limit of 0.000568775.
The command exits 1 and records `FAIL`. A short run or a run without the
static control records `INCOMPLETE`.

The [migration ledger](../../docs/architecture/migrations/m31256-stratified-poiseuille-reproduction-2026-12-10.json) distinguishes the replay from the
unavailable original run files and cluster confirmation.
