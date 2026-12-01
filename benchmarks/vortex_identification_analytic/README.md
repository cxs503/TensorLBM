# Lamb–Oseen vortex identification analytic case

The maintained runner: [verify_vortex_identification.py](verify_vortex_identification.py).
From the repository root with the solver installed or PYTHONPATH=src:

    PYTHONPATH=src python benchmarks/vortex_identification_analytic/verify_vortex_identification.py

Outputs go to the existing ignored artifacts/vortex_identification_verification/ directory.
The [published manual](../../docs/vortex_identification_verification.md) retains its URL and historical numerical claims.

The migration used real CPU Torch, including the original 32/64/128/256/512 grid ladder.
Original and final formatted runner have identical AST and generated **byte-identical** table and both figures,
and identical stdout/stderr. The raw output measured Q relative L-infinity error at n=128 =
0.00388976671 versus the unchanged threshold 0.03.
This is real migration compatibility evidence for the analytic post-processor, not a claim that all physical benchmarks have been rerun or accepted.

- [Actual migration table](evidence/migration-replay-2026-12-01/table.json)
- [Actual field/profile figure](evidence/migration-replay-2026-12-01/fig1_q_field_profiles.png)
- [Actual convergence figure](evidence/migration-replay-2026-12-01/fig2_convergence.png)
- [Original script bytes](../../development/verification/vortex-identification-history/original_verify_vortex_identification.py.txt)
- [Migration ledger](../../docs/architecture/migrations/thermal-d12-and-analytic-diagnostics-2026-12-01.json)

The original generation of the historical report's raw figure/table files was not recovered.
Current registry scientific acceptance remains unevaluated; actual migration output is separate.
