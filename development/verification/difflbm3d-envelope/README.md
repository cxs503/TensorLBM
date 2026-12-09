# Differentiable 3-D LBM cost envelope

The [original report](../../../docs/DIFFLBM_3D_COST_ENVELOPE.md) contains the driver commands, experiments, and recorded results for m20072. This archive holds the [driver](bench_difflbm3d_envelope.py) and its [renderer](figures_difflbm3d_envelope.py). The separate [m20141 audit](../../../docs/AUDIT_M20141_DIFFLBM3D.md) records the later delivery's findings.

The renderer reads `artifacts/difflbm3d_envelope/` and writes to the ignored `figures/difflbm3d_envelope/`. The first figure can be written before the renderer fails on a missing physics input. A partial render is insufficient to reproduce the report. See the [migration ledger](../../../docs/architecture/migrations/difflbm3d-envelope-tools-2026-12-09.json) for the original source objects and missing inputs.
