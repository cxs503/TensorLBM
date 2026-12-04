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

Run the same scoped configuration from the repository root, using an ignored
output path for new results.

```sh
PYTHONPATH=src python -m tensorlbm.opt_loop_tau_recovery \
    --tracks twin16 --seeds 0 --out runs/opt_loop_tau_recovery/twin16-seed0.json
```

The [evidence ledger](../../../docs/architecture/migrations/opt-loop-m30016-evidence-2026-12-04.json)
records the source revisions, original checksums and the archived database receipt.
