# Taylor–Green relaxation-time recovery

The inverse case recovers relaxation time τ and Reynolds number from decay
observations on a periodic grid. The [m15399 report](../../../docs/OPT_LOOP_TAU_RECOVERY.md)
defines the analytic reference, the independent seeds, the noise arms and the
fixed-amplitude control. The [earlier audit](../../../docs/board_audit/m15449/REPORT.md)
records the missing full-run evidence.

The [m30016 audit](../../../docs/m30016/AUDIT.md) records a separate CPU replay
for `twin16`, seed 0. The [replay JSON](../../../docs/m30016/audit_repro_twin16_seed0.json)
and [convergence figure](../../../docs/m30016/audit_repro_convergence.png) are
available. That arm reported Re = 48.0000000123 against 48.0. The 18-run original
JSON and original figure are absent from the inspected Git trees. Full-campaign
acceptance remains unevaluated.

The later [m30021 delivery](../../../docs/m30021/README.md) has a distinct
[benchmark harness](../../LBM-OPTLOOP-TAU-RE/README.md), [run payload](../../../docs/m30021/artifacts/opt_loop_tau_recovery.json),
convergence traces and published results. The [m30119 audit](../../../docs/m30119/report.md)
found that the payload contains 12 of the 15 required combinations. The missing
combinations are `analytic32` with seeds 0, 1 and 2. The prior m15399 evidence gap
and the later m30021 coverage gap apply to their respective executions.

Run the same scoped configuration from the repository root, using an ignored
output path for new results.

```sh
PYTHONPATH=src python -m tensorlbm.opt_loop_tau_recovery \
    --tracks twin16 --seeds 0 --out runs/opt_loop_tau_recovery/twin16-seed0.json
```

The [evidence ledger](../../../docs/architecture/migrations/opt-loop-m30016-evidence-2026-12-04.json)
records the source revisions, original checksums and the archived database receipt.
The [m30021 and m30119 ledger](../../../docs/architecture/migrations/opt-loop-m30021-coverage-2026-12-05.json)
records the later evidence and the coverage check.
