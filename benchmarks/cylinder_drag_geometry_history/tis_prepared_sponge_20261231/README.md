# Prepared static sponge, D20 40D CPU throughput (2026-12-31)

TensorLBM solver-local optimization, no external infrastructure contract change. Preserve the existing equilibrium-difference formula and calculate only nonzero-sigma cells. Static compact gather/scatter plus padded SIMD tail, supports D3Q19/D3Q27. Opt-in via --sponge-backend prepared_sparse, default remains dense. Checkpoint, grid/domain identity distinguish backends, no silent resume. Finite populations assumed, static sigma, no GPU or full-length parity claim.

Actual 400x800x1 warmed initial field from the converged-in-time but physically rejected D20 source, real 24-step CPU pair, 20 samples per force channel. Original first run 12.028 s dense vs 5.940 s prepared, 2.025x. Initial regression small-grid parity failed with max population diff 1.49e-7 and two CV/lift discrepancies. Padding the compact spatial axis to multiples of 64 and preparing the indices/coefficients once resolved that case. Final pair 10.281 s vs 8.698 s (1.182x, concurrent CPU load) with zero differences across full populations and all three histories; this is not a universal speed claim. Final 59 targeted tests passed, two environment warnings. Actual evolved 1800-step 40D checkpoint single sponge application also bitwise identical; active cells 60800/320000. No general guarantee of bitwise parity outside tested cases/hardware. The original 40D run continued with dense sponge and unchanged physics, target 20000 steps, warmup 4000, statistics 16000. Archived partial audit is not an admission. No AMR/SUBOFF validation promotion.

Reproduce real paired run:
```bash
PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python benchmarks/cylinder_drag_geometry_history/tis_prepared_sponge_20261231/compare_cpu.py --initial-state D20-lateral40D/initial.pt --out outputs/tis_sponge_pair --steps 24
```
