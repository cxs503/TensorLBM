# CPU square-duct Poiseuille replay

This case records the periodic, body-force-driven D3Q19 setup from
[PR #2811](https://github.com/cxs503/TensorLBM/pull/2811). The separate
[finite-length rectangular-duct benchmark](../../verified/poiseuille_3d_duct/README.md)
uses inlet and outlet conditions and a different acceptance gate.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python3 development/experiments/square_duct/bench_square_duct_poiseuille.py \
  --resolution 32 --tau 1.0 --steps 20000 --force 1e-5 --output-dir outputs/square-duct-native
```

The unmodified CPU runner completed all 20,000 steps. It computed
`fRe = 30.08247` against 56.908, a 47.14% error. Its
strict 5% criterion failed and the command exited with code 1.

The [original result](replays/2026-12-31/results.json) retains the exact output
bytes. The [execution receipt](replays/2026-12-31/execution.json) records the
source hashes, command, terminal velocity field and independent metric checks.
A second run reproduced the reported averages and captured the full velocity
history. The first collision increment was 0.5 times the configured force at
the default relaxation time.
