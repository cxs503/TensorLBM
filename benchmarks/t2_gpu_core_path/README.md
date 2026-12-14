# T2 core-path benchmark evidence

The maintained entry point is [bench.py](bench.py). The archived evidence
covers separate parts of the core-path evaluation.

- [m32090 benchmark output](evidence/m32090/bench_full.json) and
  [CUDA availability probe](evidence/m32090/gpu_probe.json).
- [m32092 CPU/eager Pareto summary](evidence/m32092/pareto.json) and
  [source rows](evidence/m32092/pareto_points.jsonl).
- [Archive tools](../../development/verification/tensorlbm_gpu_bench/README.md)
  and the [migration ledger](../../docs/architecture/migrations/papers-root-followup-m32090-m32092-2026-12-14.json).

The weak and strong scaling campaign has its own
[benchmark record](../tensorlbm_gpu_scaling/README.md).
