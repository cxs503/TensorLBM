# TIS prepared static control-volume observer (2026-12-31)
Owner: TensorLBM solver-local diagnostic; no TensorPlatform/TensorBench API change.
The dense observer reconstructs Q-wide streaming masks and momentum inventories on each step. The optional prepared observer precomputes source indices once for a fixed CV and solid mask, performs local population differences before FP64 reduction, and never influences collision, streaming or wall populations. Dense remains default; prepared is explicitly identified in checkpoints and cannot silently resume into a different observer. Grid and domain convergence reject mixed observer backends. Inputs must be finite FP32/FP64; rebuild after geometry changes. GPU/SDAA speed and long-time prepared runs are unverified.

Real paired CPU experiment: 400x400x1 D20, 80 steps from the exact prior remeshed D10 initial state with warm-up 4 only for timing. 76 recorded samples per force channel. Both population tensors and every observed force sample are bitwise equal (max abs error zero). Speedup 1.407x for this one sequential pair (26.015 s vs 18.488 s); variable CPU contention and ordering mean this is not a universal throughput result. No physical accuracy claim or change to any acceptance threshold. D12 and long D20 computations retain dense observer.

Reproduce with the initial state digest in the report:
```bash
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python benchmarks/cylinder_drag_geometry_history/tis_prepared_cv_20261231/compare_cpu.py --initial-state D20/initial.pt --out outputs/tis_cv_pair --steps 80
```
Raw FP64 forces archived for both paths; the raw verifier from tis_wake_evidence_20261231 verifies exact hashes. Local first regression 74 passed, subsequent grid/domain/backend contracts 38 passed (overlapping suites; do not add counts). An initial fixture used an invalid 3-cell nonperiodic z extent; corrected to 5, did not change implementation or acceptance. The 80-step run is a software parity and performance diagnostic only.
