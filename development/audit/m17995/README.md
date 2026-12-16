# m17995 MPI ghost-exchange report

The [published report](../../../docs/XVAL-LBM-MPI-GHOST-EXCHANGE-KERNEL-FUSED.md)
and the [tracked result JSON](../../../xval/XVAL-LBM-MPI-GHOST-EXCHANGE-KERNEL-FUSED/results.json)
record the original campaign. The [benchmark entry](../../../benchmarks/cross_validation/mpi_ghost_exchange_reference/benchmark_case.json)
also indexes the later reference audits and their distinct results.

To regenerate the report and payload offline from the checkout root:

```sh
python development/audit/m17995/emit_xval_report.py --dry-run
```

Generated files go to ignored `outputs/historical/m17995/` by default. Use
`--out` to select a replay directory. The original input JSON remains the
source of the reported numbers. The four original figure files are absent
from the expected input directory. See the
[migration ledger](../../../docs/architecture/migrations/m17995-mpi-ghost-report-placement-2026-12-16.json)
for checksums, the offline comparison, and the missing inputs for the
separate reducer.
