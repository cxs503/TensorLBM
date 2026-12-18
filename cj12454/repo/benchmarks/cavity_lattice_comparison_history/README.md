# Coarse D3Q27/D3Q19 cavity comparison — historical driver discovery

- [Original byte-identical driver](../../development/verification/cavity-lattice-comparison-history/generate_cavity_artifacts.py)
- [Actual migration replay JSON](evidence/migration-replay-2026-12-02/results.json)
- [Fresh comparison figure](evidence/migration-replay-2026-12-02/cavity_error_comparison.png)

This is a historical coarse-grid comparison, separate from the formal cavity
benchmark. The driver uses a coarse simulation condition different from the
Ghia Re=400 reference, as its own note states. Original dated result/figures
were not tracked in the source tree. Actual before/after JSON matches except
elapsed-time fields and all three images are byte-identical. No new scientific
qualification or promotion of its historical claim is made.
