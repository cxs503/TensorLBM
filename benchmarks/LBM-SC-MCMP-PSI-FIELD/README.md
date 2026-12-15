# Two-component Shan–Chen droplet

R3 tests component 1 bulk coexistence at (G_{12}=-2.5) on a 96×96 periodic grid. The [recorded R3 result](results.json) reached its stabilization criterion at step 3,250. Relative errors against the [TensorLBM MCMP Laplace case](../case_pool/mcmp_laplace/artifacts/summary.json) were 3.651% for the inner density, 0.000435% for the outer density and 3.651% for the density ratio. All three fall within the recorded 5% threshold. Independent cross-solver validation remains open.

Run the recorded R3 configuration from the repository root and direct output to a scratch directory.

```bash
PYTHONPATH=src python benchmarks/LBM-SC-MCMP-PSI-FIELD/run.py \
  --G 2.5 --domain 96,96 --steps 8000 --threads 8 \
  --out outputs/mcmp-psi-field-r3-replay
```

The earlier total-density comparison at (G_{12}=-1.2) recorded a failure. The [R1 verdict](https://github.com/cxs503/TensorLBM/blob/ef4bc5fec0f8ff7b9a05c3cff306dbb500cfc632/benchmarks/LBM-SC-MCMP-PSI-FIELD/verdict.json) and the [R2 diagnostics](diag_r2_results.json) retain that evidence. The [reference audit](../LBM-SHAN-CHEN-PSI/case.json) records that the earlier Palabos comparison was never run. The [figure data](fig_data_r3.json) is tracked. The [intake ledger](../../docs/architecture/migrations/m32290-mcmp-psi-field-intake-2026-12-15.json) records source hashes and the missing PNGs.
