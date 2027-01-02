# MPI ghost exchange cross-validation archive

The registered case groups the original fused ghost exchange study, the R2 reference correction, and the partial R3 replay. The [published report](../../../docs/XVAL-LBM-MPI-GHOST-EXCHANGE-KERNEL-FUSED.md) and [independent audit](../../../docs/AUDIT_m18155_XVAL_LBM_MPI_GHOST_FUSED.md) describe their respective scopes.

From the checkout root, inspect the relocated campaign driver:

```bash
PYTHONPATH=src python benchmarks/cross_validation/mpi_ghost_exchange_reference/tools/xval_mpi_ghost_fused.py --help
```

The driver accepts `--only` and `--out`. Its default destination is `outputs/mpi-ghost-fused/`. Use an explicit output directory for each replay. The [former driver](https://github.com/cxs503/TensorLBM/blob/474fec01ce441ae0c0976a0240f73f152764a6d9/scripts/xval_mpi_ghost_fused.py) is pinned for reproducing commands quoted by the historical reports.

The placement check rendered the archived `n64_r2` result with both entry points. The raw field checkpoint for the slice panel is absent from the tracked tree. See the [migration ledger](../../../docs/architecture/migrations/mpi-ghost-driver-and-suboff-evidence-2027-01-02.json) for the renderer check, source fingerprints, and remaining replay prerequisites.
