# Mission 31062 Re=10 sphere drag audit

The [historical figure renderer](make_audit_figures.py) requires the original results JSON and force CSV in the case's run directory. It writes new images to `runs/LBM-SPHERE-DRAG-RE10/m31062_figures/`.

- [Registered benchmark](../../../benchmarks/LBM-SPHERE-DRAG-RE10/README.md)
- [Original audit record](../../../benchmarks/LBM-SPHERE-DRAG-RE10/audit.json)
- [Original published figures](../../../docs/31062/figures)
- [Migration and evidence inventory](../../../docs/architecture/migrations/m31062-m30997-concurrent-intake-2026-12-09.json)

The original figure files are preserved. The Git tree lacks the raw run bundle and a completed result for cj9462. The archived renderer was checked statically. The figures were not regenerated.
