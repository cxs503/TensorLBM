# IN130-N03 weak-compressibility report tools

These offline scripts render the historical [IN130-N03 report](../../../docs/reports/IN130-N03-weak-compressibility.md). Run them from the repository root with Python. Figure generation additionally requires NumPy and Matplotlib. The report builder reads `verification.json`, optional low-Mach cylinder records and the generated figures from the same artifact directory.

```bash
python development/verification/in130-n03-weak-compressibility/plot_weak_compressibility.py --artifacts "$artifact_dir"
python development/verification/in130-n03-weak-compressibility/build_weak_compressibility_report.py \
  --artifacts "$artifact_dir" --docs-out outputs/in130/report.md --payload-out outputs/in130/report.json
```

The recorded `artifacts/IN130-N03/verification.json` and original `raw/` inputs were not recovered from the tracked tree. Keep the published report at its existing URL.

Run the relocated campaign tools from the repository root.

~~~bash
PYTHONPATH=src python development/verification/in130-n03-weak-compressibility/run_weak_compressibility_campaign.py --help
bash development/verification/in130-n03-weak-compressibility/run_weak_compressibility_local.sh
bash development/verification/in130-n03-weak-compressibility/run_weak_compressibility_fixed_re.sh
~~~

The fixed-Re launcher uses the campaign log directory under logs/in130n03/. The original shards remain unavailable for a full historical replay. The [migration ledger](../../../docs/architecture/migrations/in130-n03-launcher-placement-2026-12-28.json) records the pinned legacy paths and compatibility probes.
