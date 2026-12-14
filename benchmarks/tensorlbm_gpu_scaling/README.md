# TensorLBM weak and strong scaling benchmark

The archived run used a CPU. It recorded one-rank baselines for the strong and
weak scaling cases. The two- and four-rank cases were skipped in both
configurations because CUDA was unavailable. The archived run provides no
multi-GPU scaling measurement.

- [Original report](../../docs/reports/tensorlbm-gpu-bench/evidence_pack.md)
- [Original result JSON](evidence/scaling_results.json)
- [Migration and evidence ledger](../../docs/architecture/migrations/papers-root-reentry-m32087-m32091-2026-12-14.json)

The [runner](../tensorlbm_gpu_scaling.py) exposes its options through
`python benchmarks/tensorlbm_gpu_scaling.py --help`. The runner writes new
results to `outputs/tensorlbm-gpu-bench/scaling_results.json` so they cannot
overwrite the archived result. The archived report's multi-GPU launch command
still requires validation on a CUDA host.
