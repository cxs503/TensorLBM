# Taylor–Green relaxation-time recovery tools

These scripts support solver-local report generation and historical diagnostics.
The [benchmark record](../../../benchmarks/cross_validation/opt_loop_tau_recovery/README.md)
describes the measured runs, missing arms and original acceptance scope. The
[relocation ledger](../../../docs/architecture/migrations/opt-loop-tau-recovery-toolchain-2026-12-13.json)
pins the original script URLs and checksums.

Run the report renderer from the repository root. Use a scratch destination
when checking placement against the later recorded m30021 run.

```sh
PYTHONPATH=src python development/verification/opt_loop_tau_recovery/make_opt_loop_figures.py \
    --json docs/m30021/artifacts/opt_loop_tau_recovery.json \
    --out /tmp/opt_loop_tau_recovery-placement.png
```

The renderer performs a short Taylor–Green decay for panel A and reads the
existing JSON for panels B–C. The m30021 payload still lacks three analytic32
runs. The earlier three-figure renderer requires the missing six-track original.
The n=8 producer writes its reduced diagnostic under the current working
directory and uses a different JSON shape. Run it in scratch with the canonical
package installed and keep its output separate from the campaign payload.

The published reports keep their URLs. The active m30021 assembler calls the
relocated renderer. Audit snapshots still refer to their original worktrees.
