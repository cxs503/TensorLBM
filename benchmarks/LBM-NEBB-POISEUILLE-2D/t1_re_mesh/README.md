# NEBB T1 Reynolds and mesh ladder

The [case configuration](case.json) preserves the source delivery's Reynolds and mesh tiers. The [runner](run.py) uses the maintained TensorLBM solver. Use the repository root as the working directory.

```bash
PYTHONPATH=src python benchmarks/LBM-NEBB-POISEUILLE-2D/t1_re_mesh/run.py --out runs/t1_nebb_poiseuille
```

The [figure renderer](make_figures.py) expects its original input at `runs/t1_nebb_poiseuille_full/results.json`. Select that output directory when running the case specifically for the renderer. The original result, verdict and figures were absent from the Git delivery. The archived parent case's results describe its own experiments.

[Migration ledger and compatibility limits](../../../docs/architecture/migrations/m35888-nebb-t1-papers-root-recovery-2026-12-29.json).
