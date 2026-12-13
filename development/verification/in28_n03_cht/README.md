# IN28-N03 conjugate heat-transfer verification

[Published report](../../../docs/reports/report_in28_n03_conjugate_ht.md) · [Module guide](../../../docs/modules/conjugate_thermal.md) ·
[Original delivery #884](https://github.com/cxs503/TensorLBM/pull/884) ·
[Migration ledger](../../../docs/architecture/migrations/in28-n03-cht-toolchain-2026-12-13.json)

Run the archived commands from the repository root. The driver uses the
canonical `src/tensorlbm/conjugate_thermal` package.

```bash
python development/verification/in28_n03_cht/run_in28_n03_validation.py --out artifacts/in28_n03
python development/verification/in28_n03_cht/make_in28_n03_report.py
```

The renderer expects the driver's original layout under `artifacts/in28_n03/`.
It writes generated figures and a report payload there and writes the Markdown
report to `docs/reports/report_in28_n03_conjugate_ht.md`. To preserve the tracked report, render from a separate
worktree. The original case JSON, field arrays and plot bundle are absent from
the inspected Git tree and delivery #884. The published report still records
the failures against the original heat-transfer targets and the unresolved
1% near-critical Rayleigh window. The [independent cavity audit](../../../docs/M16921_CAVITY_STABILITY_ANCHOR_AUDIT.md)
retains its historical path references. Original script URLs are pinned in
the migration ledger.
